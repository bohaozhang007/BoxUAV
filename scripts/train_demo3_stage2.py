"""Fine-tune Demo3 Setting 6 on DJI-Park with a fresh AdamW state."""

import dataclasses
import functools
import json
import logging
from pathlib import Path

import jax
import tyro

from openpi.training import config
from openpi.training import data_loader
from openpi.training import sharding
from openpi.training import weight_loaders

if __package__:
    from . import train
else:
    import train


ROOT = Path(__file__).resolve().parents[1]


@dataclasses.dataclass(frozen=True)
class Args:
    """Fine-tune the production Demo3 Setting 6 checkpoint on DJI-Park."""

    # Stage 1 checkpoint step directory or its params subdirectory.
    stage1: Path = ROOT / "checkpoints/boxuav_pi05/demo3_setting6/211416"
    # DJI-Park train split containing episodes.json.
    train_dir: Path = ROOT.parent / "data/demo3_300/train"
    # New run under checkpoints/boxuav_pi05. Existing runs are protected.
    exp_name: str = "demo3_setting6_park"
    # Number of fine-tuning epochs.
    num_epochs: int = 12
    # Save only at the end of training instead of after every epoch.
    save_final_only: bool = False
    # Data loader worker processes.
    num_workers: int = 8
    # Devices per FSDP group. Use 1 for data parallelism without parameter sharding.
    fsdp_devices: int = 1
    # Verify initialization and trace a training step on CPU without training.
    check: bool = False


def stage2_config(args: Args) -> config.TrainConfig:
    base = config.get_config(
        "boxuav_pi05",
        demo3=True,
        use_rgb_crop=True,
    )
    source = args.stage1.expanduser().resolve()
    params = source if source.name == "params" else source / "params"
    # Inherit the production freeze filter: train SigLIP, language LoRA and the full action expert.
    return dataclasses.replace(
        base,
        exp_name=args.exp_name,
        data=dataclasses.replace(
            base.data,
            data_dir=str(args.train_dir.expanduser().resolve()),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(params)),
        lr_schedule=dataclasses.replace(
            base.lr_schedule,
            peak_lr=5e-6,
            decay_lr=5e-7,
        ),
        assets_base_dir=str(ROOT / "assets"),
        checkpoint_base_dir=str(ROOT / "checkpoints"),
        num_epochs=args.num_epochs,
        num_workers=args.num_workers,
        fsdp_devices=args.fsdp_devices,
        save_every_epochs=args.num_epochs if args.save_final_only else 1,
        resume=False,
        overwrite=False,
    )


def validate_inputs(cfg: config.TrainConfig) -> None:
    manifest = Path(cfg.data.data_dir) / "episodes.json"
    episodes = json.loads(manifest.read_bytes())
    if not episodes or any(e["split"] != "train" or e["map_name"] != "DJI_Park" for e in episodes):
        raise ValueError(f"Expected only DJI-Park training episodes in {manifest}")

    params = Path(cfg.weight_loader.params_path)
    if not (params / "_METADATA").is_file():
        raise FileNotFoundError(f"Missing Stage 1 Orbax parameters at {params}. Set --stage1 to the checkpoint step.")
    assets = params.parent / "assets"
    metadata = assets / "metadata.json"
    if not metadata.is_file():
        logging.warning("Parameters only. Cannot verify the Stage 1 setting or normalization statistics.")
        return
    saved = json.loads(metadata.read_bytes())["train_config"]
    if saved["name"] != cfg.name or not saved.get("demo3"):
        raise ValueError(f"Expected a BoxUAV Demo3 checkpoint in {metadata}")
    model = dataclasses.asdict(cfg.model)
    for key in (
        "use_rgb_crop",
        "rgb_crop_scale",
        "use_depth",
        "action_horizon",
        "paligemma_variant",
        "action_expert_variant",
    ):
        if saved["model"].get(key) != model[key]:
            raise ValueError(f"Stage 1 setting mismatch for {key} in {metadata}")
    # Compare values so checkpoints saved before the v2 directory rename still work.
    data = saved["data"]
    source_id = data["assets"]["asset_id"] or data["repo_id"]
    original = assets / source_id / "norm_stats.json"
    expected = cfg.assets_dirs / cfg.data.assets.asset_id / "norm_stats.json"
    if json.loads(original.read_bytes()) != json.loads(expected.read_bytes()):
        raise ValueError(f"Stage 1 normalization in {original} differs from {expected}")


def check_initialization(cfg: config.TrainConfig) -> None:
    """Load weights on CPU and trace a real batch without updates or checkpoint writes."""
    jax.config.update(
        "jax_platforms",
        "cpu",
    )
    loader = data_loader.create_data_loader(
        dataclasses.replace(
            cfg,
            num_workers=0,
        ),
        num_batches=1,
    )
    cfg = train._resolve_training_schedule(  # noqa: SLF001
        cfg,
        loader,
    )
    batch = next(iter(loader))
    mesh = sharding.make_mesh(1)
    rng = jax.random.key(cfg.seed)
    state, _ = train.init_train_state(
        cfg,
        rng,
        mesh,
        resume=False,
    )
    jax.block_until_ready(state)
    with sharding.set_mesh(mesh):
        jax.eval_shape(
            functools.partial(
                train.train_step,
                cfg,
            ),
            rng,
            state,
            batch,
        )
    print(
        f"Stage 2 check passed. Initial step {int(state.step)}, {loader.num_batches_per_epoch} steps per epoch, "
        f"{cfg.num_train_steps} steps total, {cfg.lr_schedule.warmup_steps} warmup steps."
    )


def main(args: Args) -> None:
    logging.basicConfig()
    cfg = stage2_config(args)
    validate_inputs(cfg)
    print(f"Stage 1 weights: {cfg.weight_loader.params_path}")
    print(f"Park train split: {cfg.data.data_dir}, normalization: {cfg.data.assets.asset_id}")
    print(f"Stage 2 checkpoints: {cfg.checkpoint_dir}")
    if args.check:
        check_initialization(cfg)
    else:
        train.main(cfg)


if __name__ == "__main__":
    main(tyro.cli(Args))
