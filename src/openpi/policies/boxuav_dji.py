"""Compact vocabulary and Gemma inference for onboard Demo3 Setting 6."""

import dataclasses
import logging
from pathlib import Path

from flax import traverse_util
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts

from openpi.models import gemma
from openpi.models.pi0 import Pi0
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer


MAINTAIN_ALTITUDE = "Approach the vehicle in the bounding box while maintaining altitude."
PROMPTS = (
    MAINTAIN_ALTITUDE,
    *(
        f"Approach the vehicle in the bounding box while descending by {meters} meters."
        for meters in (10, 15, 20, 25)
    ),
)


@dataclasses.dataclass(
    frozen=True,
    kw_only=True
)
class OnboardConfig(Pi0Config):
    """Use the compact shape in config.load without changing the training config."""

    vocab_size: int

    def create(
        self,
        rng
    ):
        return Pi0(
            self,
            rngs=nnx.Rngs(rng),
            vocab_size=self.vocab_size
        )


def trim_last_layer(key: tuple[str, ...]) -> bool:
    """Whether a path relative to llm/layers needs only the first N-1 slices."""
    return key[0] in ("mlp", "pre_ffw_norm") or key[:2] in (
        ("attn", "q_einsum"),
        ("attn", "attn_vec_einsum")
    )


class OnboardLLM(nnx.Module):
    """Separate the shortened prefix scan from the full action expert scan."""

    def __init__(
        self,
        llm: nnx_bridge.ToNNX,
        trimmed: dict[tuple[str, ...], jax.Array]
    ):
        """Install after time precomputation, before Policy captures the weights.

        The loader supplies the shortened arrays directly. Only the prefix
        pre-attention norm and KV projection still need their final slices.
        """
        module = llm.module
        depth = module.configs[0].depth
        prefix = {}
        action = {}
        for key, param in traverse_util.flatten_dict(llm.layers).items():
            if trim_last_layer(key):
                weight = trimmed[key]
                if weight.shape != (depth - 1, *param.value.shape[1:]):
                    raise ValueError(f"Unexpected trimmed shape for {key}: {weight.shape}")
                prefix[key] = nnx.Param(weight)
            elif key[0] == "pre_attention_norm" or key[:2] == ("attn", "kv_einsum"):
                prefix[key] = nnx.Param(param.value[:-1])
            else:
                action[key] = param

        # Linen scans every parameter in a scope along the same layer axis.
        # Give each scan its own scope so the action time tables keep all N rows.
        configs = [
            dataclasses.replace(
                config,
                depth=depth - 1
            )
            for config in module.configs
        ]
        self.prefix = nnx_bridge.ToNNX(module.clone(configs=configs))
        self.prefix.linen_attributes = ("embedder", "layers", "last_norm_scale", "last_kv")
        self.prefix.embedder = llm.embedder
        self.prefix.layers = traverse_util.unflatten_dict(prefix)
        self.prefix.last_norm_scale = nnx.Param(llm.layers["pre_attention_norm"]["scale"].value[-1])
        # Preserve both LoRA factors when the checkpoint has unmerged adapters.
        self.prefix.last_kv = {
            name: nnx.Param(param.value[-1])
            for name, param in llm.layers["attn"]["kv_einsum"].items()
        }
        self.action = nnx_bridge.ToNNX(module)
        self.action.linen_attributes = ("layers", "final_norm_1")
        self.action.layers = traverse_util.unflatten_dict(action)
        self.action.final_norm_1 = llm.final_norm_1

    def __call__(
        self,
        inputs,
        *,
        positions=None,
        mask=None,
        method=None,
        kv_cache=None,
        adarms_cond=None
    ):
        if method == "embed":
            return self.prefix(
                inputs,
                method="embed"
            )
        prefix, suffix = inputs
        if prefix is None:
            return self.action(
                inputs,
                positions=positions,
                mask=mask,
                kv_cache=kv_cache,
                adarms_cond=adarms_cond
            )
        if (
            suffix is not None or
            kv_cache is not None or
            adarms_cond is not None
        ):
            raise ValueError("Onboard prefix prefill requires a standalone prefix")
        cache = self.prefix(
            prefix,
            positions,
            mask,
            method="prefill_with_final_kv"
        )
        return [None, None], cache


class OnboardVocabulary:
    def __init__(
        self,
        tokenizer: PaligemmaTokenizer
    ):
        # SentencePiece splits digits. Probe every state bin, including -1
        # below the training quantile, in the original template with BOS/pad.
        values = np.linspace(
            -1.0,
            1.0,
            257
        )
        ids = set()
        for prompt in PROMPTS:
            for value in (-2.0, *values):
                tokens, _ = tokenizer.tokenize(
                    prompt,
                    np.full(
                        4,
                        value
                    )
                )
                ids.update(tokens.tolist())
        self.rows = np.asarray(
            sorted(ids),
            dtype=np.int64
        )
        self._indices = {token: index for index, token in enumerate(self.rows)}

    def __call__(
        self,
        data: dict
    ) -> dict:
        # Keep the original token order, sequence length and attention mask.
        tokens = data["tokenized_prompt"]
        try:
            data["tokenized_prompt"] = np.asarray(
                [self._indices[token] for token in tokens],
                dtype=tokens.dtype
            )
        except KeyError as error:
            raise ValueError(f"Token {error.args[0]} is outside the onboard vocabulary") from error
        return data

    def restore_embedding(
        self,
        params_path: Path,
        key: tuple[str, ...],
        sharding: jax.sharding.Sharding
    ) -> jax.Array:
        # Read the original Orbax OCDBT/Zarr array one compressed chunk at a
        # time. Only the selected rows are ever materialized on the GPU.
        table = ts.open(
            {
                "driver": "zarr",
                "kvstore": {"driver": "ocdbt", "base": params_path.as_uri() + "/"},
                "path": ".".join(("params", *key)),
            },
            open=True,
            read=True
        ).result()
        if table.shape[0] != gemma.PALIGEMMA_VOCAB_SIZE:
            raise ValueError(f"Unexpected PaliGemma embedding shape: {table.shape}")
        chunk_rows = table.chunk_layout.read_chunk.shape[0]
        chunks = self.rows // chunk_rows
        weights = np.concatenate([
            table[self.rows[chunks == chunk]].read().result() for chunk in np.unique(chunks)
        ]).astype(
            jnp.bfloat16,
            copy=False
        )
        logging.info(
            'event=onboard_embedding rows=%d full_rows=%d bytes=%d default_prompt="%s"',
            len(self.rows),
            table.shape[0],
            weights.nbytes,
            MAINTAIN_ALTITUDE
        )
        return jax.device_put(
            weights,
            sharding
        ).block_until_ready()
