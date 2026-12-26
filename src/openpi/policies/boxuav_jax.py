"""Checkpoint-driven BoxUAV inference without training or PyTorch dependencies."""

import json
import logging
import math
import os
from pathlib import Path
import tempfile

from flax import nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from openpi import transforms
from openpi.models import gemma
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies.boxuav_policy import BoxUAVInputs
from openpi.policies.boxuav_policy import BoxUAVOutputs
from openpi.policies.boxuav_policy import DrawBoxes
from openpi.policies.policy import Policy
from openpi.shared import normalize
from openpi.shared.boxuav_checkpoint import policy_metadata
from openpi.shared.jetson import has_jetson_gpu


_TIME_NORMS = ("pre_attention_norm_1", "pre_ffw_norm_1", "final_norm_1")
_LLM_LAYERS = ("PaliGemma", "llm", "layers")


def _onboard_time_tables(
    model,
    path: Path,
    cached: bool
):
    llm = model.PaliGemma.llm
    norms = {name: llm.layers[name] for name in _TIME_NORMS[:-1]}
    norms["final_norm_1"] = llm.final_norm_1
    # Store raw BF16 bits because NumPy's .npy format loses the bfloat16 dtype.
    if cached:
        with np.load(
            path,
            allow_pickle=False
        ) as tables:
            steps = tables["final_norm_1"].shape[0]
            for name, norm in norms.items():
                bits = tables[name]
                shape = norm["Dense_0"]["bias"].value.shape
                if bits.dtype != np.uint16 or bits.shape != (*shape[:-1], steps, shape[-1]):
                    raise ValueError(f"Invalid {name} in {path}")
                del norm["Dense_0"]
                norm["time_table"] = nnx.Param(jax.device_put(bits.view(jnp.bfloat16)))
        del model.time_mlp_in, model.time_mlp_out
        model._time_table_steps = steps
        logging.info(
            "event=loaded_time_conditions path=%s",
            path
        )
        return

    model.precompute_time_conditions()
    # CPU projections can round differently. Only persist tables built on the target GPU.
    if jax.default_backend() != "gpu":
        return
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            output = Path(staging) / path.name
            np.savez(
                output,
                **{name: np.asarray(norm["time_table"].value).view(np.uint16) for name, norm in norms.items()}
            )
            output.replace(path)
    except OSError as error:
        logging.warning(
            "Could not cache time conditions at %s: %s",
            path,
            error
        )


def _w8a16_keys(
    metadata: dict,
    enabled: bool
) -> set[tuple[str, ...]]:
    """Validate the backbone MLP before loading and preserve its four stored dtypes."""
    prefix = ("PaliGemma", "llm", "layers", "mlp")
    keys = {key[:-1] if key[-1] == "value" else key: key for key in metadata}
    preserve = set()
    for name in ("gating_einsum", "linear"):
        weight = keys.get((*prefix, name))
        scale = keys.get((*prefix, f"{name}_scale"))
        if not enabled:
            if scale is not None or (weight is not None and metadata[weight].dtype == jnp.int8):
                raise ValueError(f"Quantized {name} requires the gemma_2b_w8a16 variant")
            continue
        if weight is None or metadata[weight].dtype != jnp.int8:
            raise ValueError(f"W8A16 requires INT8 mlp/{name}")
        if scale is None or metadata[scale].dtype != jnp.float32:
            raise ValueError(f"W8A16 requires FP32 mlp/{name}_scale")
        shape = metadata[weight].shape
        if metadata[scale].shape != (*shape[:-2], 1, shape[-1]):
            raise ValueError(f"Invalid per-channel scale shape for mlp/{name}")
        preserve.update((weight, scale))
    return preserve


def _restore_params(
    params_path: Path,
    vocabulary=None,
    *,
    mlp_w8a16: bool = False,
    cached_time: bool = False,
    trimmed_out: dict[tuple[str, ...], jax.Array] | None = None
):
    """Restore one tensor at a time, optionally returning shortened layers in trimmed_out."""
    if trimmed_out is not None:
        from openpi.policies import boxuav_dji

    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    restored = {}
    with ocp.PyTreeCheckpointer() as reader:
        metadata = traverse_util.flatten_dict(reader.metadata(params_path)["params"])
        preserve = _w8a16_keys(
            metadata,
            mlp_w8a16
        )
        if vocabulary is not None:
            embedding = ("PaliGemma", "llm", "embedder", "input_embedding")
            key = embedding if embedding in metadata else (*embedding, "value")
            # Exclude this leaf from the normal full-device Orbax restore.
            metadata.pop(key)
            restored[embedding] = vocabulary.restore_embedding(
                params_path,
                key,
                sharding
            )
        if cached_time:
            # Keep only the shapes for config.load. Orbax never reads these weights.
            for key in tuple(metadata):
                if key[0] in ("time_mlp_in", "time_mlp_out") or any(name in key for name in _TIME_NORMS):
                    output_key = key[:-1] if key[-1] == "value" else key
                    restored[output_key] = jax.ShapeDtypeStruct(
                        metadata.pop(key).shape,
                        jnp.bfloat16
                    )
        entries = sorted(
            metadata.items(),
            key=lambda entry: math.prod(entry[1].shape),
            reverse=True
        )
        for index, (key, value) in enumerate(entries):
            output_key = key[:-1] if key[-1] == "value" else key
            if trimmed_out is not None and output_key == ("PaliGemma", "llm", "final_norm", "scale"):
                # Only the action expert consumes a final normalized output.
                restored[output_key] = jax.ShapeDtypeStruct(
                    value.shape,
                    jnp.bfloat16
                )
                continue
            trim = (
                trimmed_out is not None and
                output_key[:3] == _LLM_LAYERS and
                boxuav_dji.trim_last_layer(output_key[3:])
            )
            item = traverse_util.unflatten_dict({("params",) + key: value})
            restore_args = traverse_util.unflatten_dict({
                ("params",) + key: ocp.ArrayRestoreArgs(
                    sharding=sharding,
                    restore_type=jax.Array,
                    # Orbax truncates the layer axis before transferring to the GPU.
                    global_shape=(value.shape[0] - 1, *value.shape[1:]) if trim else None,
                    strict=not trim,
                    # None keeps the stored dtype and avoids a redundant Orbax copy.
                    dtype=None if key in preserve or value.dtype == jnp.bfloat16 else jnp.bfloat16
                )
            })
            # An explicit empty transform tree enables partial restore in
            # Orbax 0.11.13: only the requested leaf is read from the checkpoint.
            part = reader.restore(
                params_path,
                args=ocp.args.PyTreeRestore(
                    item=item,
                    restore_args=restore_args,
                    transforms={}
                )
            )
            leaf = traverse_util.flatten_dict(part)[("params",) + key]
            leaf.block_until_ready()
            if trim:
                # config.load validates the original tree. OnboardLLM replaces
                # these shape-only entries after building the action time tables.
                trimmed_out[output_key[3:]] = leaf
                restored[output_key] = jax.ShapeDtypeStruct(
                    value.shape,
                    leaf.dtype
                )
            else:
                restored[output_key] = leaf
            del part
            if index % 10 == 0 or index + 1 == len(entries):
                print(
                    f"Restored {index + 1}/{len(entries)} tensors",
                    flush=True
                )
    return traverse_util.unflatten_dict(restored)


def create_policy(
    checkpoint_dir: Path,
    tokenizer_path: Path | None = None,
    machine: str | None = None
) -> Policy:
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    metadata = json.loads((checkpoint_dir / "assets" / "metadata.json").read_text())
    saved = metadata["train_config"]
    if saved["name"] != "boxuav_pi05":
        raise ValueError(f"Expected boxuav_pi05, got {saved['name']}")
    config = Pi0Config(**saved["model"])
    if not config.pi05:
        raise ValueError("Expected a pi05 checkpoint.")
    data = saved["data"]
    # Older Setting 6 checkpoints used Setting 1 stats. Always honor the
    # training asset recorded in this checkpoint for both directions.
    asset_id = data["assets"]["asset_id"] or data["repo_id"]
    norm_stats = normalize.load(checkpoint_dir / "assets" / asset_id)
    info = policy_metadata(
        checkpoint_dir,
        metadata,
        config
    )
    info["norm_stats_asset_id"] = asset_id
    tokenizer = PaligemmaTokenizer(
        config.max_token_len,
        tokenizer_path=str(tokenizer_path) if tokenizer_path is not None else None,
        machine=machine
    )
    vocabulary = None
    default_prompt = None
    # The CLI also defaults to the DJI tokenizer on desktop machines.
    dji_onboard = (
        (machine or os.environ.get("OPENPI_MACHINE")) == "dji" and
        has_jetson_gpu() and
        info["demo"] == 3 and
        info["setting"] == 6
    )
    if dji_onboard:
        from openpi.policies import boxuav_dji

        vocabulary = boxuav_dji.OnboardVocabulary(tokenizer)
        config = boxuav_dji.OnboardConfig(
            **saved["model"],
            vocab_size=len(vocabulary.rows)
        )
        info["supported_prompts"] = boxuav_dji.PROMPTS
        # Both server warmup and the local inference probe omit the prompt.
        # Supply the onboard default before BoxUAVInputs applies its fallback.
        default_prompt = boxuav_dji.MAINTAIN_ALTITUDE
    time_path = checkpoint_dir / "assets" / "time_conditions.npz"
    dji_gpu = dji_onboard and jax.default_backend() == "gpu"
    cached_time = (
        dji_gpu and
        time_path.is_file() and
        time_path.stat().st_mtime_ns >= (checkpoint_dir / "params" / "manifest.ocdbt").stat().st_mtime_ns
    )
    trim_prefix = (
        dji_gpu and
        jnp.dtype(config.dtype) == jnp.bfloat16 and
        config.paligemma_variant in ("gemma_2b_lora", "gemma_2b_w8a16")
    )
    trimmed = {} if trim_prefix else None
    params = _restore_params(
        checkpoint_dir / "params",
        vocabulary,
        mlp_w8a16=gemma.get_config(config.paligemma_variant).mlp_w8a16,
        cached_time=cached_time,
        trimmed_out=trimmed
    )
    model = config.load(params)
    if dji_onboard:
        # Release the restore tree so replaced weights can be freed before Policy captures the model.
        del params
        _onboard_time_tables(
            model,
            time_path,
            cached_time
        )
        if trimmed is not None:
            model.PaliGemma.llm = boxuav_dji.OnboardLLM(
                model.PaliGemma.llm,
                trimmed
            )
            logging.info(
                "event=onboard_final_kv variant=%s trimmed_tensors=%d",
                config.paligemma_variant,
                len(trimmed)
            )
    return Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(default_prompt),
            BoxUAVInputs(
                use_depth=config.use_depth,
                depth_only=config.depth_only,
                depth_min=data["depth_min"],
                depth_max=data["depth_max"],
                use_rgb_crop=config.use_rgb_crop,
                rgb_crop_scale=config.rgb_crop_scale
            ),
            transforms.Normalize(
                norm_stats,
                use_quantiles=True
            ),
            transforms.ResizeImages(
                224,
                224
            ),
            DrawBoxes(enabled=not config.depth_only),
            transforms.TokenizePrompt(
                tokenizer,
                discrete_state_input=config.discrete_state_input
            ),
            *([vocabulary] if vocabulary is not None else []),
            transforms.PadStatesAndActions(config.action_dim),
        ],
        output_transforms=[
            transforms.Unnormalize(
                norm_stats,
                use_quantiles=True
            ),
            BoxUAVOutputs(),
        ],
        metadata=info,
    )
