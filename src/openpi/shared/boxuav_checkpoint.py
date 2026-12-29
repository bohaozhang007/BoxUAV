"""BoxUAV checkpoint paths and model metadata, independent of either client."""

from pathlib import Path


CHECKPOINT_ROOT = Path(__file__).resolve().parents[3] / "checkpoints"


def checkpoint_path(value: str) -> Path:
    """A configuration path is relative to BoxUAV/checkpoints."""
    path = Path(value)
    if (
        path.is_absolute() or
        not path.parts or
        ".." in path.parts
    ):
        raise ValueError("Expected a relative checkpoint_dir under BoxUAV/checkpoints")
    return CHECKPOINT_ROOT / path


def policy_metadata(
    checkpoint_dir: Path,
    metadata: dict,
    model
) -> dict:
    saved = metadata["train_config"]
    # Older Demo2 checkpoints predate the demo3 flag. Experiment names are labels.
    demo3 = saved.get(
        "demo3",
        saved["data"].get(
            "demo3",
            False
        )
    )
    if model.use_rgb_crop:
        setting = 6
    elif not model.use_depth:
        setting = 1
    elif model.rgb_roi_grid_size:
        setting = 4 if model.depth_only else 5
    else:
        setting = 3 if model.depth_only else 2

    # Explicit external paths still work for standalone simulation. Do not
    # publish the server's absolute filesystem layout over HTTP.
    relative = None
    if checkpoint_dir.is_relative_to(CHECKPOINT_ROOT):
        relative = checkpoint_dir.relative_to(CHECKPOINT_ROOT).as_posix()
    return {
        "model": "BoxUAV",
        "checkpoint_dir": relative,
        "demo": 3 if demo3 else 2,
        "setting": setting,
        "exp_name": saved.get("exp_name"),
        "checkpoint_step": metadata.get("step"),
        "use_depth": model.use_depth,
        "depth_only": model.depth_only,
        "use_rgb_crop": model.use_rgb_crop,
        "rgb_crop_scale": model.rgb_crop_scale if model.use_rgb_crop else None,
        "action_horizon": model.action_horizon,
    }
