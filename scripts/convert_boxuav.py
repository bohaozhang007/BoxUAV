"""Merge BoxUAV pi05 Gemma LoRA into a new Orbax checkpoint, optionally using W8A16."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from flax import traverse_util
import jax
from ml_dtypes import bfloat16
import numpy as np
import orbax.checkpoint as ocp

from openpi.models import gemma


def quantize_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One FP32 scale per output channel. The input axis is always second to last."""
    scale = np.max(
        np.abs(weight),
        axis=-2,
        keepdims=True
    ) / 127.0
    if not np.isfinite(scale).all():
        raise ValueError("Non-finite Gemma MLP weight")
    scale[scale == 0] = 1.0
    quantized = np.clip(
        np.rint(weight / scale),
        -127,
        127
    )
    return quantized.astype(np.int8), scale


def merge_mlp(
    weight: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    w8a16: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    # Process each scanned layer separately to bound FP32 temporary memory.
    result = np.empty(
        weight.shape,
        dtype=np.int8 if w8a16 else bfloat16
    )
    scales = None
    if w8a16:
        scales = np.empty(
            (*weight.shape[:-2], 1, weight.shape[-1]),
            dtype=np.float32
        )
    for layer in range(weight.shape[0]):
        # FeedForward._dot adds the adapter directly, without alpha/rank.
        merged = a[layer].astype(np.float32) @ b[layer].astype(np.float32)
        merged += weight[layer]
        if scales is None:
            result[layer] = merged
        else:
            result[layer], scales[layer] = quantize_int8(merged)
    return result, scales


def merge_attention(
    name: str,
    weight: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    scale: float
) -> np.ndarray:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    if name == "attn_vec_einsum":
        # Einsum._make_lora_eqns: BTNH,NHL->BTL then BTL,NLD->BTD.
        # The second contraction sums B over heads independently of A.
        b = b.sum(
            axis=-3,
            keepdims=True
        )
    return (weight.astype(np.float32) + scale * (a @ b)).astype(bfloat16)


def convert_params(
    reader: ocp.PyTreeCheckpointer,
    path: Path,
    w8a16: bool
) -> dict:
    original = traverse_util.flatten_dict(
        reader.metadata(path)["params"],
        sep="/"
    )
    keys = {key.removesuffix("/value"): key for key in original}
    output = {}
    cpu = jax.devices("cpu")[0]

    def read(name: str) -> np.ndarray:
        # Restore only this leaf, keeping the original checkpoint precision.
        key = keys.pop(name)
        item = traverse_util.unflatten_dict(
            {"params/" + key: original[key]},
            sep="/"
        )
        args = jax.tree.map(
            lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray),
            item
        )
        part = reader.restore(
            path,
            args=ocp.args.PyTreeRestore(
                item=item,
                restore_args=args,
                transforms={}
            )
        )
        return traverse_util.flatten_dict(
            part["params"],
            sep="/"
        )[key]

    def store(
        name: str,
        value: np.ndarray
    ):
        output[f"params/{name}/value"] = jax.device_put(
            value,
            cpu
        ).block_until_ready()

    layers = "PaliGemma/llm/layers"
    for name in ("gating_einsum", "linear"):
        key = f"{layers}/mlp/{name}"
        weight, scales = merge_mlp(
            read(key),
            read(key + "_lora_a"),
            read(key + "_lora_b"),
            w8a16
        )
        store(
            key,
            weight
        )
        if scales is not None:
            store(
                key + "_scale",
                scales
            )
        del weight

    scale = gemma.get_config("gemma_2b_lora").lora_configs["attn"].scaling_value
    for name in ("q_einsum", "kv_einsum", "attn_vec_einsum"):
        key = f"{layers}/attn/{name}"
        store(
            key + "/w",
            merge_attention(
                name,
                read(key + "/w"),
                read(key + "/lora_a"),
                read(key + "/lora_b"),
                scale
            )
        )

    # Keep the full vocabulary for desktop inference and onboard row selection.
    for key in sorted(keys):
        if "lora" in key:
            raise ValueError(f"Unmerged LoRA parameter: {key}")
        store(
            key,
            read(key).astype(
                bfloat16,
                copy=False
            )
        )
    return traverse_util.unflatten_dict(
        output,
        sep="/"
    )


def convert(
    source: Path,
    destination: Path,
    w8a16: bool
):
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the source checkpoint")
    metadata = json.loads((source / "assets/metadata.json").read_text())
    saved = metadata["train_config"]
    model = saved["model"]
    if (
        saved["name"] != "boxuav_pi05" or
        not model["pi05"] or
        model["paligemma_variant"] != "gemma_2b_lora" or
        model["dtype"] != "bfloat16"
    ):
        raise ValueError("Expected a BF16 BoxUAV pi05 gemma_2b_lora checkpoint")
    model["paligemma_variant"] = "gemma_2b_w8a16" if w8a16 else "gemma_2b"

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        root = Path(staging) / "checkpoint"
        shutil.copytree(
            source / "assets",
            root / "assets"
        )
        (root / "assets/metadata.json").write_text(json.dumps(
            metadata,
            indent=2
        ) + "\n")
        with ocp.PyTreeCheckpointer() as reader:
            params = convert_params(
                reader,
                source / "params",
                w8a16
            )
            reader.save(
                root / "params",
                args=ocp.args.PyTreeSave(
                    item=params,
                    save_args=jax.tree.map(
                        lambda _: ocp.SaveArgs(chunk_byte_size=64 * 1024**2),
                        params
                    )
                )
            )
        root.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--w8a16",
        action="store_true",
        help="Quantize only Gemma MLP weights. Default: merge LoRA in BF16."
    )
    args = parser.parse_args()
    jax.config.update(
        "jax_platforms",
        "cpu"
    )
    convert(
        args.checkpoint_dir,
        args.output_dir,
        args.w8a16
    )
    print(f"Saved {args.output_dir}")


if __name__ == "__main__":
    main()
