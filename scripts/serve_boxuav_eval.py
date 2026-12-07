"""Serial HTTP evaluation for BoxUAV.

POST /reset to start an episode and learn whether depth is required. Then POST
each observation to /predict, including the first. Fields: image (base64 RGB
image), box (pixel xyxy, exclusive right/bottom), pose ([x_cm,y_cm,z_cm,yaw_deg]),
and, when requested, depth_mm (base64 16-bit grayscale PNG). The action response
contains the predicted chunk of body-frame [forward_m,right_m,up_m,delta_yaw_rad].
"""

import argparse
import base64
from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, request
import numpy as np
from openpi_client.boxuav_geometry import relative_state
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


def create_app(policy) -> Flask:
    app = Flask(__name__)
    use_depth = policy.metadata["use_depth"]
    ready = False
    reference = None

    @app.post("/reset")
    def reset():
        nonlocal ready, reference
        reference = None
        ready = True
        return jsonify(
            status="success",
            metadata={"use_depth": use_depth}
        )

    @app.post("/predict")
    def predict():
        nonlocal reference
        if not ready:
            return jsonify(
                status="error",
                message="Call /reset before /predict"
            ), 409
        try:
            current = read_frame(
                request.get_json(),
                use_depth
            )
            first = current if reference is None else reference
            state = relative_state(
                first["pose"],
                current["pose"]
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return jsonify(
                status="error",
                message=str(exc)
            ), 400

        inputs = {
            "reference_rgb": first["rgb"],
            "current_rgb": current["rgb"],
            "reference_box": first["box"],
            "target_box": current["box"],
            "state": state,
        }
        if use_depth:
            inputs["reference_depth"] = first["depth"]
            inputs["current_depth"] = current["depth"]
        output = policy.infer(inputs)
        actions = np.asarray(output["actions"])
        if (
            actions.ndim != 2 or
            actions.shape[1] != 4 or
            len(actions) == 0 or
            not np.isfinite(actions).all()
        ):
            raise ValueError("Expected a nonempty finite [H, 4] action chunk")
        if reference is None:
            reference = first
        return jsonify(
            status="success",
            action=actions.tolist()
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8002
    )
    args = parser.parse_args()
    from boxuav_policy_loader import create_policy

    app = create_app(create_policy(args.checkpoint_dir))
    app.run(
        host="0.0.0.0",
        port=args.port,
        threaded=False,
        use_reloader=False
    )


if __name__ == "__main__":
    main()
