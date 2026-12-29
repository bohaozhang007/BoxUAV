import logging

import einops
import flax.linen as nn
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")

_DEFAULT_NUM_STEPS = 10
_REFERENCE_KEYS = ("reference_rgb", "reference_crop")
# Each reference view carries SigLIP tokens and a mask. The box MLP
# contributes a single array shared by both views.
ReferenceFeatures = dict[str, tuple[jax.Array, jax.Array] | jax.Array]


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"],
    embedding_dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


def _time_condition(
    timestep: jax.Array,
    mlp_in: nnx.Linear,
    mlp_out: nnx.Linear
) -> jax.Array:
    embedding = posemb_sincos(
        timestep,
        mlp_in.in_features
    )
    return nnx.swish(mlp_out(nnx.swish(mlp_in(embedding))))


def pool_box_feature(
    features: at.Float[at.Array, "b h w d"],
    box: at.Float[at.Array, "b 4"]
) -> at.Float[at.Array, "b 1 d"]:
    """Average patch features by overlap area with a normalized xyxy box."""
    _, height, width, _ = features.shape
    box = box.astype(jnp.float32)
    x_edges = jnp.arange(width + 1) / width
    y_edges = jnp.arange(height + 1) / height
    overlap_x = jnp.maximum(
        jnp.minimum(
            box[:, 2:3],
            x_edges[None, 1:]
        ) - jnp.maximum(
            box[:, 0:1],
            x_edges[None, :-1]
        ),
        0.0
    )
    overlap_y = jnp.maximum(
        jnp.minimum(
            box[:, 3:4],
            y_edges[None, 1:]
        ) - jnp.maximum(
            box[:, 1:2],
            y_edges[None, :-1]
        ),
        0.0
    )
    weights = overlap_y[:, :, None] * overlap_x[:, None, :]
    area = jnp.sum(
        weights,
        axis=(1, 2),
        keepdims=True
    )
    weights = weights / jnp.where(
        area > 0,
        area,
        1.0
    )
    pooled = jnp.einsum(
        "bhw,bhwd->bd",
        weights,
        features.astype(jnp.float32)
    )
    return pooled[:, None, :].astype(features.dtype)


class Pi0(_model.BaseModel):
    def __init__(
        self,
        config: pi0_config.Pi0Config,
        rngs: nnx.Rngs,
        *,
        vocab_size: int = _gemma.PALIGEMMA_VOCAB_SIZE
    ):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self._time_table_steps: int | None = None
        self.image_keys = config.image_keys
        self.use_depth = config.use_depth
        self.depth_only = config.depth_only
        self.rgb_roi_grid_size = config.rgb_roi_grid_size
        if self.rgb_roi_grid_size not in (0, 1):
            raise ValueError("RGB ROI pooling currently supports only rgb_roi_grid_size=0 or 1.")
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
                vocab_size=vocab_size,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        fake_obs = config.fake_obs()
        fake_image = fake_obs.images["reference_rgb"]
        if self.depth_only and not self.rgb_roi_grid_size:
            fake_image = None
        img.lazy_init(
            fake_image,
            depth_image=fake_obs.depth_images["reference_rgb"] if self.use_depth else None,
            train=False,
            rngs=rngs,
        )
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        # Separate two-token encoders for the reference and current-frame input boxes.
        width = paligemma_config.width
        self.ref_encoder_in = nnx.Linear(
            4,
            1024,
            rngs=rngs
        )
        self.ref_encoder_out = nnx.Linear(
            1024,
            2 * width,
            rngs=rngs
        )
        self.current_encoder_in = nnx.Linear(
            4,
            1024,
            rngs=rngs
        )
        self.current_encoder_out = nnx.Linear(
            1024,
            2 * width,
            rngs=rngs
        )
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def precompute_time_conditions(
        self,
        num_steps: int = _DEFAULT_NUM_STEPS
    ) -> None:
        """Convert a loaded pi0.5 model to fixed-step inference before Policy captures its state."""
        if not self.pi05 or num_steps <= 0:
            raise ValueError("Time tables require pi0.5 and a positive step count")
        if self._time_table_steps is not None:
            if self._time_table_steps != num_steps:
                raise ValueError("Reload the checkpoint to change the precomputed step count")
            return

        llm = self.PaliGemma.llm
        norms = (
            llm.layers["pre_attention_norm_1"],
            llm.layers["pre_ffw_norm_1"],
            llm.final_norm_1,
        )
        dtype = llm.module.embed_dtype
        graph, state = nnx.split((self.time_mlp_in, self.time_mlp_out))
        projections = tuple({k: v.value for k, v in norm["Dense_0"].items()} for norm in norms)

        @jax.jit
        def build(
            state,
            projections
        ):
            mlp_in, mlp_out = nnx.merge(
                graph,
                state
            )
            attention, ffw, final = projections
            dense = nn.Dense(
                3 * mlp_out.out_features,
                dtype=dtype
            )

            def step(
                time,
                _
            ):
                condition = _time_condition(
                    time[None],
                    mlp_in,
                    mlp_out
                )

                def project(params):
                    return dense.apply(
                        {"params": params},
                        condition
                    )[0]

                # Match the sampler's FP32 recurrence and single-example Dense operations.
                return time + (-1.0 / num_steps), (
                    jax.lax.map(
                        project,
                        attention
                    ),
                    jax.lax.map(
                        project,
                        ffw
                    ),
                    project(final),
                )

            _, (attn_table, ffw_table, final_table) = jax.lax.scan(
                step,
                1.0,
                None,
                length=num_steps
            )
            # Gemma scans the layer axis first. The final norm has no layer axis.
            return attn_table.swapaxes(
                0,
                1
            ), ffw_table.swapaxes(
                0,
                1
            ), final_table

        tables = jax.block_until_ready(build(
            state,
            projections
        ))
        for norm, table in zip(
            norms,
            tables,
            strict=True
        ):
            del norm["Dense_0"]
            norm["time_table"] = nnx.Param(table)
        del self.time_mlp_in, self.time_mlp_out
        self._time_table_steps = num_steps
        logger.info(
            "event=precomputed_time_conditions steps=%d bytes=%d",
            num_steps,
            sum(table.nbytes for table in tables)
        )

    def _encode_reference_box(
        self,
        box: jax.Array
    ) -> jax.Array:
        return self.ref_encoder_out(nnx.gelu(self.ref_encoder_in(box)))

    @at.typecheck
    def encode_reference(
        self,
        obs: _model.Observation
    ) -> ReferenceFeatures:
        """Encode the Setting 6 reference views and box once per episode."""
        if "reference_crop" not in self.image_keys:
            raise ValueError("Reference caching requires BoxUAV Setting 6.")
        obs = _model.preprocess_observation(
            None,
            obs,
            train=False,
            image_keys=_REFERENCE_KEYS
        )
        features: ReferenceFeatures = {"reference_box_tokens": self._encode_reference_box(obs.reference_box)}
        for name in _REFERENCE_KEYS:
            tokens, _ = self.PaliGemma.img(
                obs.images[name],
                train=False
            )
            features[name] = (tokens, obs.image_masks[name])
        return features

    @at.typecheck
    def embed_prefix(
        self,
        obs: _model.Observation,
        *,
        reference_features: ReferenceFeatures | None = None
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        roi_tokens = []
        roi_masks = []
        reference_tokens = None
        if reference_features is not None:
            views = reference_features.keys() - {"reference_box_tokens"}
            if "reference_crop" not in self.image_keys or views != set(_REFERENCE_KEYS):
                raise ValueError("Expected both Setting 6 reference views.")
            reference_tokens = reference_features.get("reference_box_tokens")
        # Setting 6 encodes both crops after the full frames with the same SigLIP weights.
        for name in self.image_keys:
            if reference_features is not None and name in reference_features:
                image_tokens, image_mask = reference_features[name]
            else:
                image = obs.images[name]
                image_mask = obs.image_masks[name]
                depth_image = obs.depth_images[name] if self.use_depth and obs.depth_images is not None else None
                if self.depth_only:
                    if depth_image is None:
                        raise ValueError("depth_only requires both reference and current depth images.")
                    image = None
                image_tokens, image_features = self.PaliGemma.img(
                    image,
                    depth_image=depth_image,
                    train=False
                )
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    image_mask,
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]
            if self.rgb_roi_grid_size:
                # Setting 4 encodes RGB separately; setting 5 reuses the fused features above.
                if self.depth_only:
                    _, image_features = self.PaliGemma.img(
                        obs.images[name],
                        train=False
                    )
                box = obs.reference_box if name == "reference_rgb" else obs.target_box
                roi_tokens.append(
                    pool_box_feature(
                        image_features["logits_2d"],
                        box
                    ).astype(image_tokens.dtype)
                )
                roi_masks.append(obs.image_masks[name][:, None])

        batch_size, _, width = image_tokens.shape
        # Training and callers with a views-only cache still run the full MLP.
        if reference_tokens is None:
            reference_tokens = self._encode_reference_box(obs.reference_box)
        current_tokens = self.current_encoder_out(nnx.gelu(self.current_encoder_in(obs.target_box)))
        box_tokens = jnp.concatenate(
            [
                reference_tokens.reshape(
                    batch_size,
                    2,
                    width
                ),
                current_tokens.reshape(
                    batch_size,
                    2,
                    width
                )
            ],
            axis=1
        )
        tokens.append(box_tokens.astype(image_tokens.dtype))
        input_mask.append(
            jnp.ones(
                (batch_size, 4),
                dtype=jnp.bool_
            )
        )
        ar_mask += [False] * 4

        # Reference target token, then current target token, after the box encodings.
        tokens.extend(roi_tokens)
        input_mask.extend(roi_masks)
        ar_mask += [False] * len(roi_tokens)

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Real[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        _gemma.AdaRMSCondition | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        if self.pi05:
            action_expert_tokens = action_tokens
            if self._time_table_steps is None:
                adarms_cond = _time_condition(
                    timestep,
                    self.time_mlp_in,
                    self.time_mlp_out
                )
            else:
                if not jnp.issubdtype(
                    timestep.dtype,
                    jnp.integer
                ):
                    raise ValueError("Precomputed time conditions only support integer inference steps")
                adarms_cond = timestep
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_emb = posemb_sincos(
                timestep,
                self.action_in_proj.out_features
            )
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
        return_metrics: bool = False,
    ) -> at.Float[at.Array, "*b ah"] | tuple[at.Float[at.Array, "*b ah"], dict[str, at.Array]]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(
            preprocess_rng,
            observation,
            train=train,
            image_keys=self.image_keys
        )

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        squared_error = jnp.square(v_t - u_t)
        action_loss = jnp.mean(
            squared_error,
            axis=-1
        )
        if return_metrics:
            # Diagnostic means only; the objective still averages all padded action dimensions.
            return action_loss, {
                "action_loss": jnp.mean(squared_error[..., :4]),
                "flow_loss": jnp.mean(action_loss),
            }
        return action_loss

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = _DEFAULT_NUM_STEPS,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        reference_features: ReferenceFeatures | None = None,
    ) -> _model.Actions:
        if self._time_table_steps is not None:
            if not isinstance(
                num_steps,
                int
            ) or num_steps != self._time_table_steps:
                raise ValueError(f"Precomputed time conditions require a static num_steps={self._time_table_steps}")
        # Cached requests may omit reference pixels entirely.
        image_keys = self.image_keys
        if reference_features is not None:
            image_keys = tuple(name for name in image_keys if name not in _REFERENCE_KEYS)
        observation = _model.preprocess_observation(
            None,
            observation,
            train=False,
            image_keys=image_keys
        )
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(
            observation,
            reference_features=reference_features
        )
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def denoise(
            time,
            x_t
        ):
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation,
                x_t,
                jnp.broadcast_to(
                    time,
                    batch_size
                )
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t

        if self._time_table_steps is not None:
            # Address the exact row by integer step, independent of floating-point drift.
            return jax.lax.fori_loop(
                0,
                num_steps,
                denoise,
                noise
            )

        def step(carry):
            x_t, time = carry
            return denoise(
                time,
                x_t
            ), time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
