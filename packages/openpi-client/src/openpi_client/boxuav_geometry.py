"""Pose, action and endpoint conventions for BoxUAV closed-loop evaluation.

Simulator poses are world-frame [x_cm, y_cm, z_cm, yaw_deg]. Model states
are relative to the first measured pose. Actions are relative to the current
measured pose. Both model representations use meters and radians.
"""

import numpy as np


def _vector4(
    values,
    name: str
) -> np.ndarray:
    vector = np.asarray(
        values,
        dtype=np.float64
    )
    if vector.shape != (4,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain four finite values")
    return vector


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def relative_state(
    first_pose,
    current_pose
) -> np.ndarray:
    """Compute one policy observation directly from two measured world poses."""
    first = _vector4(
        first_pose,
        "first_pose"
    )
    current = _vector4(
        current_pose,
        "current_pose"
    )
    dx, dy, dz = (current[:3] - first[:3]) / 100.0
    yaw = np.deg2rad(first[3])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            cosine * dx + sine * dy,
            -sine * dx + cosine * dy,
            dz,
            np.deg2rad(_wrap_degrees(current[3] - first[3])),
        ],
        dtype=np.float32
    )


def action_target_pose(
    current_pose,
    action
) -> np.ndarray:
    """Convert one [forward, right, up, delta_yaw] action to a world pose command."""
    current = _vector4(
        current_pose,
        "current_pose"
    )
    forward, right, up, delta_yaw = _vector4(
        action,
        "action"
    )
    yaw = np.deg2rad(current[3])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array([
        current[0] + 100.0 * (cosine * forward - sine * right),
        current[1] + 100.0 * (sine * forward + cosine * right),
        current[2] + 100.0 * up,
        _wrap_degrees(current[3] + np.rad2deg(delta_yaw)),
    ])


def plan_chunk(actions: np.ndarray) -> tuple[np.ndarray, bool]:
    """Execute the first two actions, then stop if any action in the chunk is small."""
    actions = np.asarray(actions)
    if (
        actions.ndim != 2 or
        actions.shape[1] != 4 or
        len(actions) < 2 or
        not np.isfinite(actions).all()
    ):
        raise ValueError("Expected a finite [H, 4] chunk with at least two actions")
    small = (np.abs(actions[:, :3]) < 0.03).all(axis=1) & (np.abs(actions[:, 3]) < np.deg2rad(1.0))
    return actions[:2], bool(small.any())


def endpoint_thresholds(demo3: bool) -> tuple[float, float]:
    """Inclusive limits for position error (meters) and yaw error (degrees)."""
    return (3.0 if demo3 else 0.5), 10.0


def score_endpoint(
    final_pose,
    reference_endpoint,
    *,
    demo3: bool = False
) -> dict:
    """Score the last measured pose against the episode's demonstration endpoint."""
    final = _vector4(
        final_pose,
        "final_pose"
    )
    reference = _vector4(
        reference_endpoint,
        "reference_endpoint"
    )
    position_error_m = float(np.linalg.norm(final[:3] - reference[:3]) / 100.0)
    yaw_error_deg = float(abs(_wrap_degrees(final[3] - reference[3])))
    position_threshold_m, yaw_threshold_deg = endpoint_thresholds(demo3)
    return {
        "position_error_m": position_error_m,
        "yaw_error_deg": yaw_error_deg,
        "success": position_error_m <= position_threshold_m and yaw_error_deg <= yaw_threshold_deg,
    }
