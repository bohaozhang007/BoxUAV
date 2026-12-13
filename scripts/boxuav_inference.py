"""Lightweight inputs and command-line options shared by BoxUAV inference scripts."""

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from openpi.shared.boxuav_checkpoint import checkpoint_path


def _checkpoint_arg(value: str) -> Path:
    path = Path(value).expanduser()
    if path.parts and path.parts[0] == "boxuav_pi05":
        return checkpoint_path(value)
    return path


def _config_checkpoint(value: str) -> Path:
    try:
        directory = json.loads(Path(value).expanduser().read_text())["vla_config"]["checkpoint_dir"]
        return checkpoint_path(directory)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"Invalid vla_config.checkpoint_dir in {value}: {error}") from error


def add_policy_arguments(
    parser: argparse.ArgumentParser,
    machines=("zhongguancun", "dji")
):
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint-dir",
        type=_checkpoint_arg,
        default=checkpoint_path("boxuav_pi05/demo2_setting1/48972"),
        help="Checkpoint path or boxuav_pi05/... relative to BoxUAV/checkpoints"
    )
    source.add_argument(
        "--config",
        dest="checkpoint_dir",
        metavar="JSON",
        type=_config_checkpoint,
        help="Read vla_config.checkpoint_dir from this JSON file"
    )
    parser.add_argument(
        "--machine",
        choices=machines,
        default=os.environ.get("OPENPI_MACHINE") or "dji",
        help="Tokenizer resource preset (default: OPENPI_MACHINE or dji)."
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        help="Override the tokenizer resource path."
    )


def synthetic_observation(
    frame: np.ndarray,
    use_depth: bool
) -> dict:
    """Use the caller's original warmup or smoke-test pixels."""
    observation = {
        "reference_rgb": frame,
        "current_rgb": frame.copy(),
        "reference_box": np.asarray([56, 56, 168, 168]),
        "target_box": np.asarray([56, 56, 168, 168]),
        "state": np.zeros(
            4,
            dtype=np.float32
        ),
    }
    if use_depth:
        depth = np.ones(
            frame.shape[:2],
            dtype=np.float32
        )
        observation["reference_depth"] = depth
        observation["current_depth"] = depth
    return observation


def read_frame(
    data: dict,
    use_depth: bool
) -> dict:
    rgb_bytes = base64.b64decode(
        data["image"],
        validate=True
    )
    with Image.open(BytesIO(rgb_bytes)) as image:
        rgb = np.array(image.convert("RGB"))
    box = np.asarray(
        data["box"],
        dtype=np.float32
    )
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("box must contain four finite pixel coordinates")
    height, width = rgb.shape[:2]
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError("box must be a nonempty xyxy rectangle within the image")
    frame = {"rgb": rgb, "box": box, "pose": data["pose"]}
    if use_depth:
        depth_bytes = base64.b64decode(
            data["depth_mm"],
            validate=True
        )
        with Image.open(BytesIO(depth_bytes)) as image:
            if image.format != "PNG" or image.mode != "I;16":
                raise ValueError("depth_mm must be a 16-bit grayscale PNG")
            if image.size != (width, height):
                raise ValueError("depth_mm and image must have the same size")
            frame["depth"] = np.asarray(image).astype(np.float32) / 1000.0
    return frame
