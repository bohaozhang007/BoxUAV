"""Local Demo3 Setting 6 smoke test. Use --train for ten single-GPU updates."""

import argparse
import dataclasses
import functools
import json
import logging
import os
from pathlib import Path
import tempfile
import time

import flax.nnx as nnx
import jax

from openpi.shared import nnx_utils
from openpi.training import config
from openpi.training import data_loader
from openpi.training import sharding
from openpi.training import weight_loaders
from scripts import train

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT.parents[1] / "project_01tianjin/PointUAV/outputs/complete/demo3_fleet_full_20261216/train"
PARAMS = ROOT / "checkpoints/boxuav_pi05/demo3_setting1/186456/params"
STEPS = 10


def local_config(
    train_dir: Path,
    params: Path,
    *,
    freeze_siglip: bool,
) -> config.TrainConfig:
    base = config.get_config(
        "boxuav_pi05",
        demo3=True,
        use_rgb_crop=True,
    )
    model = dataclasses.replace(
        base.model,
        action_expert_variant="gemma_300m_lora",
        paligemma_variant="gemma_2b_lora",
        rgb_crop_scale=1.5,
    )
    freeze = model.get_freeze_filter()
    if freeze_siglip:
        freeze = nnx.Any(
            freeze,
            nnx_utils.PathRegex("PaliGemma/img/.*"),
        )
    return dataclasses.replace(
        base,
        model=model,
        freeze_filter=freeze,
        data=dataclasses.replace(
            base.data,
            data_dir=str(train_dir),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(params)),
        assets_base_dir=str(ROOT / "assets"),
        checkpoint_base_dir=str(ROOT / "outputs/demo3_local"),
        exp_name=f"setting6_{time.time_ns()}",
        batch_size=1,
        fsdp_devices=1,
        num_workers=0,
        num_epochs=None,
        num_train_steps=STEPS,
        lr_schedule=dataclasses.replace(
            base.lr_schedule,
            warmup_steps=1,
            decay_steps=STEPS,
        ),
        log_interval=1,
        save_every_epochs=None,
        save_interval=STEPS,
        resume=False,
        overwrite=False,
        wandb_enabled=False,
    )


def check(cfg: config.TrainConfig) -> None:
    """Check real inputs and trace the stock train step without updating any weights."""
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    rng = jax.random.key(cfg.seed)
    state, _ = train.init_train_state(
        cfg,
        rng,
        mesh,
        resume=True,  # Only construct the shape tree, without allocating the model.
    )
    trainable = state.params.filter(cfg.trainable_filter)
    print(f"Trainable parameters: {sum(v.value.size for v in trainable.flat_state().values()):,}")
    loader = data_loader.create_data_loader(
        cfg,
        shuffle=True,
        num_batches=1,
    )
    batch = next(iter(loader))
    obs, actions = batch
    if set(obs.images) != set(cfg.model.image_keys) or obs.depth_images:
        raise ValueError("Unexpected Demo3 image channels")
    if actions.shape != (cfg.batch_size, cfg.model.action_horizon, cfg.model.action_dim):
        raise ValueError(f"Unexpected action shape {actions.shape}")
    shapes = {k: v.shape for k, v in obs.images.items()}
    print(f"Images {shapes}, actions {actions.shape}")
    with sharding.set_mesh(mesh):
        _, metrics = jax.eval_shape(
            functools.partial(
                train.train_step,
                cfg,
            ),
            rng,
            state,
            batch,
        )
    print(f"Trace OK. Metrics: {sorted(metrics)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run ten updates on the training split. The default is a CPU shape check.",
    )
    parser.add_argument(
        "--freeze-siglip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze the visual encoder for 16 GiB GPUs. Disable on a larger GPU to train it.",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=FLEET,
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=PARAMS,
    )
    args = parser.parse_args()
    logging.basicConfig()
    source = args.train_dir.expanduser().resolve()
    params = args.params.expanduser().resolve()
    if not (params / "_METADATA").is_file():
        parser.error(f"Missing Orbax weights in {params}")
    entries = json.loads((source / "episodes.json").read_bytes())
    if not entries or any(e["split"] != "train" for e in entries):
        parser.error(f"Expected a nonempty Demo3 train split in {source}")
    os.environ.setdefault(
        "OPENPI_TOKENIZER_PATH",
        str(ROOT.parent / "water/paligemma_tokenizer.model"),
    )
    print(f"Demo3 Setting 6, train split {source} ({len(entries)} episodes), freeze_siglip={args.freeze_siglip}")
    if args.train:
        os.environ.setdefault(
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "false",
        )
        flags = os.environ.get(
            "XLA_FLAGS",
            "",
        )
        if "--xla_gpu_enable_triton_gemm" not in flags:
            os.environ["XLA_FLAGS"] = f"{flags} --xla_gpu_enable_triton_gemm=false".strip()
        devices = jax.devices()
        if len(devices) != 1 or devices[0].platform != "gpu":
            parser.error("Select one GPU with CUDA_VISIBLE_DEVICES=0")
        cfg = local_config(
            source,
            params,
            freeze_siglip=args.freeze_siglip,
        )
        print(f"Normalization asset: {cfg.data.assets.asset_id}")
        print(f"Checkpoint directory: {cfg.checkpoint_dir}")
        train.main(cfg)
        return

    jax.config.update(
        "jax_platforms",
        "cpu",
    )
    # A temporary index keeps the reader's validation cache away from the source split.
    sample = {}
    for e in entries:
        sample.setdefault(
            e["asset"],
            e,
        )
    print(f"CPU check on {len(sample)} episodes, one per vehicle model")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "episodes").symlink_to(
            source / "episodes",
            target_is_directory=True,
        )
        (path / "episodes.json").write_text(json.dumps(list(sample.values())))
        cfg = local_config(
            path,
            params,
            freeze_siglip=args.freeze_siglip,
        )
        check(cfg)


if __name__ == "__main__":
    main()
