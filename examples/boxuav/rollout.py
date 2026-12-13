"""Run one simulation episode against the BoxUAV HTTP server."""

from collections.abc import Callable
import json
from pathlib import Path

import numpy as np
from openpi_client.boxuav_geometry import score_endpoint
from openpi_client.boxuav_http_client import DEFAULT_SERVER_URL
from openpi_client.boxuav_http_client import model_metadata
from openpi_client.boxuav_http_client import predict
from openpi_client.boxuav_http_client import reset_model
from PIL import Image
from PIL import ImageDraw

from .gym3600_tasks import GymTask


def _save_frame(
    directory: Path,
    index: int,
    rgb: np.ndarray,
    box
):
    height, width = rgb.shape[:2]
    preview = Image.fromarray(rgb).resize(
        (width // 2, height // 2),
        Image.Resampling.BILINEAR
    )
    draw = ImageDraw.Draw(preview)
    if box is None:
        draw.text(
            (10, 10),
            "Box unavailable",
            fill="white",
            stroke_width=2,
            stroke_fill="black"
        )
    else:
        # Convert exclusive xyxy edges to Pillow's inclusive pixel coordinates.
        scale = np.asarray(preview.size) / (width, height)
        left, top = np.floor(np.asarray(box[:2]) * scale).astype(int)
        right, bottom = np.ceil(np.asarray(box[2:]) * scale).astype(int)
        draw.rectangle(
            (left, top, right - 1, bottom - 1),
            outline="#00ff60" if index == 0 else "#ff9600",
            width=2
        )
    preview.save(
        directory / f"{index:06d}.jpg",
        quality=90
    )


def run_episode(
    sim,
    task: GymTask,
    get_box: Callable,
    *,
    demo3: bool = False,
    frame_dir: Path | None = None,
    predict_depth_mm: Callable | None = None,
    server_url: str = DEFAULT_SERVER_URL,
    max_steps: int = 100
) -> dict:
    """get_box(rgb, first_box) supplies pixel xyxy for each observed frame.

    On the first call, first_box is the episode's annotated box. On later calls
    it is None. The provider may return None when a box is unavailable.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    # The simulator controls scene reset and scoring. The active checkpoint
    # selects the language convention, even when evaluating across datasets.
    model = model_metadata(server_url)
    if model["demo"] == 3:
        prompt = task.prompt
        if not prompt or not prompt.strip():
            raise ValueError("The Demo3 checkpoint needs a task prompt")
    elif model["demo"] == 2:
        prompt = None
    else:
        raise ValueError(f"Unknown BoxUAV demo: {model['demo']}")
    checkpoint = reset_model(
        server_url,
        prompt=prompt
    )
    if checkpoint != model:
        raise RuntimeError("BoxUAV checkpoint changed between /health and /reset")
    use_depth = checkpoint["use_depth"]
    if use_depth and predict_depth_mm is None:
        raise ValueError("The server requires depth; supply predict_depth_mm")
    if demo3:
        rgb, pose = sim.reset_task(task)
    else:
        objects = json.loads((task.episode_dir / "objects.json").read_bytes())
        rgb, pose = sim.reset_task(
            task,
            objects
        )
    start_pose = pose.copy()
    box = get_box(
        rgb,
        task.first_box
    )
    if frame_dir is not None:
        frame_dir.mkdir(parents=True)
        _save_frame(
            frame_dir,
            0,
            rgb,
            box
        )
    steps = []
    stop = None
    rejected_action = None
    while stop is None:
        if box is None:
            stop = "box_unavailable"
            break
        actions = predict(
            rgb,
            box,
            pose,
            depth_mm=predict_depth_mm(rgb) if use_depth else None,
            server_url=server_url
        )
        stop_after_chunk = (
            len(actions) >= 5 and
            np.all(np.abs(actions[-3:, :3]) < 0.03) and
            np.all(np.abs(actions[-3:, 3]) < np.deg2rad(1.0))
        )
        for action in actions[:2]:
            try:
                pose = sim.step(action)
            except ValueError as exc:
                rejected_action = {"action": action.tolist(), "error": str(exc)}
                stop = "action_rejected"
                break
            steps.append({"action": action.tolist(), "pose": pose.tolist()})
            rgb, pose = sim.observe()
            box = get_box(
                rgb,
                None
            )
            if frame_dir is not None:
                _save_frame(
                    frame_dir,
                    len(steps),
                    rgb,
                    box
                )
            if len(steps) == max_steps:
                stop = "max_steps_stop"
                break
        if stop is None and stop_after_chunk:
            stop = "small_motion_stop"

    return {
        "episode_id": task.episode_id,
        "checkpoint": checkpoint,
        "start_pose": start_pose.tolist(),
        "steps": steps,
        "stop_reason": stop,
        "rejected_action": rejected_action,
        "final_pose": pose.tolist(),
        **score_endpoint(
            pose,
            task.reference_endpoint,
            demo3=demo3
        ),
    }
