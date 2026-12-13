"""HTTP calls for a local simulator using the BoxUAV evaluation server."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


DEFAULT_SERVER_URL = "http://127.0.0.1:8002"


def _post(
    url: str,
    payload: dict,
    timeout: float
) -> dict:
    request = Request(
        url,
        data=json.dumps(
            payload,
            allow_nan=False
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urlopen(
        request,
        timeout=timeout
    ) as response:
        result = json.load(response)
    if result["status"] != "success":
        raise RuntimeError(result.get("message") or "BoxUAV request failed")
    return result


def _encode_png(pixels: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(pixels).save(
        buffer,
        format="PNG"
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def model_metadata(server_url: str = DEFAULT_SERVER_URL) -> dict:
    """Read the active model before the client chooses an episode prompt."""
    with urlopen(
        server_url.rstrip("/") + "/health",
        timeout=5
    ) as response:
        result = json.load(response)
    if result["status"] != "success" or not result["ready"]:
        raise RuntimeError("BoxUAV model is not ready")
    return result["metadata"]


def reset_model(
    server_url: str = DEFAULT_SERVER_URL,
    *,
    prompt: str | None = None
) -> dict:
    """Start an episode with an optional instruction and return checkpoint metadata."""
    result = _post(
        server_url.rstrip("/") + "/reset",
        {"prompt": prompt} if prompt is not None else {},
        10
    )
    return result["metadata"]


def predict(
    rgb: np.ndarray,
    box,
    pose,
    *,
    depth_mm: np.ndarray | None = None,
    server_url: str = DEFAULT_SERVER_URL,
    timeout: float = 180
) -> np.ndarray:
    """Send one RGB frame, pixel xyxy box (exclusive upper edges), and measured
    world pose [x_cm, y_cm, z_cm, yaw_deg]. Return [H, 4] body deltas in m/rad.
    """
    rgb = np.asarray(rgb)
    if (
        rgb.ndim != 3 or
        rgb.shape[-1] != 3 or
        rgb.dtype != np.uint8
    ):
        raise ValueError("rgb must be an HWC uint8 RGB image")
    payload = {
        "image": _encode_png(rgb),
        "box": np.asarray(box).tolist(),
        "pose": np.asarray(pose).tolist(),
    }
    if depth_mm is not None:
        depth_mm = np.asarray(depth_mm)
        if depth_mm.dtype != np.uint16 or depth_mm.shape != rgb.shape[:2]:
            raise ValueError("depth_mm must be a uint16 millimeter image aligned with rgb")
        payload["depth_mm"] = _encode_png(depth_mm)
    result = _post(
        server_url.rstrip("/") + "/predict",
        payload,
        timeout
    )
    actions = np.asarray(
        result["action"],
        dtype=np.float64
    )
    if (
        actions.ndim != 2 or
        actions.shape[1] != 4 or
        len(actions) == 0 or
        not np.isfinite(actions).all()
    ):
        raise ValueError("Expected a nonempty finite [H, 4] action chunk")
    return actions
