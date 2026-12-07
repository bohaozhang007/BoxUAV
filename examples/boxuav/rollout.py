"""Run one Gym3600 approach episode against the BoxUAV HTTP server."""

from collections.abc import Callable
import json

import numpy as np
from openpi_client.boxuav_geometry import score_endpoint
from openpi_client.boxuav_http_client import DEFAULT_SERVER_URL, predict, reset_model

from .gym3600_simulator import Gym3600Simulator
from .gym3600_tasks import GymTask


def run_episode(
    sim: Gym3600Simulator,
    task: GymTask,
    get_box: Callable,
    *,
    predict_depth_mm: Callable | None = None,
    server_url: str = DEFAULT_SERVER_URL,
    max_steps: int = 100
) -> dict:
    """get_box(rgb, first_box) supplies pixel xyxy for each inference frame.

    On the first call, first_box is the episode's annotated box. On later calls
    it is None. The provider may return None when a box is unavailable.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    use_depth = reset_model(server_url)
    if use_depth and predict_depth_mm is None:
        raise ValueError("The server requires depth; supply predict_depth_mm")
    objects = json.loads((task.episode_dir / "objects.json").read_bytes())
    rgb, pose = sim.reset_task(
        task,
        objects
    )
    start_pose = pose.copy()
    steps = []
    start_yaw = np.deg2rad(start_pose[3])
    cosine, sine = np.cos(start_yaw), np.sin(start_yaw)
    previous_pose = None
    small_count = 0
    stop = None
    rejected_action = None
    while stop is None:
        box = get_box(
            rgb,
            task.first_box if not steps else None
        )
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
        for action in actions[:2]:
            try:
                pose = sim.step(action)
            except ValueError as exc:
                rejected_action = {"action": action.tolist(), "error": str(exc)}
                stop = "action_rejected"
                break
            steps.append({"action": action.tolist(), "pose": pose.tolist()})
            if previous_pose is not None:
                # UAV-Flow compares displacements along the initial pose's axes, in cm.
                dx, dy, dz, dyaw = pose - previous_pose
                forward = cosine * dx + sine * dy
                right = -sine * dx + cosine * dy
                yaw_deg = (dyaw + 180.0) % 360.0 - 180.0
                if (
                    abs(forward) < 3.0 and
                    abs(right) < 3.0 and
                    abs(dz) < 3.0 and
                    abs(yaw_deg) < 1.0
                ):
                    small_count += 1
                else:
                    small_count = 0
            previous_pose = pose
            if small_count >= 5:
                stop = "small_motion_stop"
                break
            if len(steps) == max_steps:
                stop = "max_steps_stop"
                break
        if stop is None:
            rgb, pose = sim.observe()

    return {
        "episode_id": task.episode_id,
        "start_pose": start_pose.tolist(),
        "steps": steps,
        "stop_reason": stop,
        "rejected_action": rejected_action,
        "final_pose": pose.tolist(),
        **score_endpoint(
            pose,
            task.reference_endpoint
        ),
    }
