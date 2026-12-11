"""Compatibility command for the shared pi05 setting1 JAX server.

Simulation and aircraft clients use the same server and observation protocol.
The existing --checkpoint-dir/--port command now forwards to serve_boxuav_jax.
Frame decoding remains here for reuse by the shared server.
"""

import base64
from io import BytesIO

import numpy as np
from PIL import Image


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


def main():
    # Import lazily: the shared server imports read_frame from this module.
    from serve_boxuav_jax import main as serve

    serve()


if __name__ == "__main__":
    main()
