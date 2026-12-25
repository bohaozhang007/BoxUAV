"""Static input vocabulary for onboard Demo3 Setting 6 inference."""

import dataclasses
import logging
from pathlib import Path

import flax.nnx as nnx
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
