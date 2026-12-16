import dataclasses
import math
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = True
    # Include aligned single-channel log-depth in the input specification.
    use_depth: bool = True
    # Use depth for full-frame tokens: repeat log-depth to three channels through its own convolution.
    # RGB and depth convolutions share the SigLIP Transformer.
    depth_only: bool = False
    # Add one target-region token per frame after the box tokens; 0 disables, 1 enables.
    # With depth_only=True use separate RGB features (setting 4); otherwise use fused features (setting 5).
    rgb_roi_grid_size: int = 0
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    pytorch_compile_mode: str | None = "max-autotune"

    # Setting 6 adds two RGB views cropped from the original frames before resizing.
    use_rgb_crop: bool = False
    rgb_crop_scale: float = 1.5  # Square side as a multiple of the longer box edge.

    def __post_init__(self):
        if self.depth_only and not self.use_depth:
            raise ValueError("depth_only requires use_depth=True.")
        if self.rgb_roi_grid_size not in (0, 1):
            raise ValueError("RGB ROI pooling currently supports only rgb_roi_grid_size=0 or 1.")
        if self.rgb_roi_grid_size > 0 and not self.use_depth:
            raise ValueError("Target-region tokens require use_depth=True for settings 4 and 5.")
        if self.use_rgb_crop and self.use_depth:
            raise ValueError("Setting 6 requires use_depth=False.")
        if self.use_rgb_crop and not 1 <= self.rgb_crop_scale < math.inf:
            raise ValueError("rgb_crop_scale must be finite and at least 1.")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @property
    def image_keys(self) -> tuple[str, ...]:
        """Image order shared by the observation spec and the visual prefix."""
        if self.use_rgb_crop:
            return (*_model.IMAGE_KEYS, "reference_crop", "current_crop")
        return _model.IMAGE_KEYS

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_keys = self.image_keys
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        depth_spec = jax.ShapeDtypeStruct(
            [batch_size, *_model.IMAGE_RESOLUTION, 1],
            jnp.float32
        )
        box_spec = jax.ShapeDtypeStruct(
            [batch_size, 4],
            jnp.float32
        )

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images=dict.fromkeys(
                    image_keys,
                    image_spec
                ),
                image_masks=dict.fromkeys(
                    image_keys,
                    image_mask_spec
                ),
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                depth_images=dict.fromkeys(
                    image_keys,
                    depth_spec
                ) if self.use_depth else None,
                reference_box=box_spec,
                target_box=box_spec,
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
