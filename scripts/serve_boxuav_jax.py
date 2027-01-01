"""Shared BoxUAV pi05 JAX server for simulation and onboard inference.

GET /health reports model readiness. POST /reset starts an episode with an
optional prompt that applies to every prediction until the next reset.
POST /predict uses the evaluation protocol: base64 image, pixel xyxy box, and
world pose [x_cm, y_cm, z_cm, yaw_deg]. Include depth_mm when requested by
/reset. Returns body-frame actions in m/rad. Set return_preview to true to
include the transformed current RGB frame as preview_png_hex, with the
current crop on the right when the model uses RGB crops.
One local client owns the episode; requests and inference execute serially.
"""

import argparse
import io
import logging
import time

from flask import Flask
from flask import jsonify
from flask import request
import numpy as np
from openpi_client.boxuav_geometry import relative_state
from PIL import Image
from werkzeug.exceptions import HTTPException

if __package__:
    from . import boxuav_inference
else:
    import boxuav_inference

# Preserve the decoder import used by existing server callers.
read_frame = boxuav_inference.read_frame


class PolicySession:
    def __init__(
        self,
        policy
    ):
        self.policy = policy
        self.use_depth = policy.metadata["use_depth"]
        self.cache_reference = getattr(
            policy,
            "_encode_reference",
            None
        ) is not None
        self.horizon = int(policy.metadata["action_horizon"])
        if self.horizon < 2:
            raise ValueError("At least two predicted actions are required")
        self.reference = None
        self.prompt = None
        self.episode = 0
        self.round = 0
        self.ready = False

    def infer(
        self,
        inputs: dict,
        return_preview: bool = False
    ) -> tuple[np.ndarray, np.ndarray | None]:
        try:
            options = {"return_input_images": True} if return_preview else {}
            result = self.policy.infer(
                inputs,
                **options
            )
            actions = np.asarray(result["actions"])
            preview = None
            if return_preview:
                images = result["input_images"]
                preview = images["current_rgb"]
                if "current_crop" in images:
                    preview = np.concatenate(
                        (preview, images["current_crop"]),
                        axis=1
                    )
            if actions.shape != (self.horizon, 4) or not np.isfinite(actions).all():
                raise RuntimeError("Policy returned an invalid action chunk")
        except Exception as exc:
            if self.cache_reference and self.reference is None:
                # A failed first prediction may already have populated the policy cache.
                self.policy.reset()
            raise RuntimeError("Policy inference failed") from exc
        return actions, preview

    def warmup(self):
        started = time.perf_counter()
        logging.info("event=warmup_started")
        frame = np.zeros(
            (224, 224, 3),
            dtype=np.uint8
        )
        inputs = boxuav_inference.synthetic_observation(
            frame,
            self.use_depth
        )
        self.infer(inputs)
        self.ready = True
        logging.info(
            "event=warmup_finished elapsed_s=%.3f",
            time.perf_counter() - started
        )

    def reset(
        self,
        prompt: str | None = None
    ) -> dict:
        if prompt is not None and (not isinstance(
            prompt,
            str
        ) or not prompt.strip()):
            raise ValueError("prompt must be a nonempty string")
        supported = self.policy.metadata.get("supported_prompts")
        if (
            supported and
            prompt is not None and
            prompt not in supported
        ):
            raise ValueError("Unsupported prompt for this model. See supported_prompts in /health.")
        self.policy.reset()
        self.reference = None
        self.prompt = prompt
        self.episode += 1
        self.round = 0
        logging.info(
            "event=episode_reset episode=%d",
            self.episode
        )
        return {
            "status": "success",
            "metadata": self.policy.metadata,
        }

    def predict(
        self,
        data: dict
    ) -> dict:
        current = read_frame(
            data,
            use_depth=self.use_depth
        )
        first = current if self.reference is None else self.reference
        state = relative_state(
            first["pose"],
            current["pose"]
        )
        logging.info(
            "event=inference_started episode=%d round=%d image_shape=%s box=%s state=%s",
            self.episode,
            self.round + 1,
            current["rgb"].shape,
            current["box"].tolist(),
            state.tolist()
        )
        started = time.perf_counter()
        inputs = {
            "current_rgb": current["rgb"],
            "target_box": current["box"],
            "state": state,
        }
        if self.reference is None or not self.cache_reference:
            inputs["reference_rgb"] = first["rgb"]
            inputs["reference_box"] = first["box"]
        if self.prompt is not None:
            inputs["prompt"] = self.prompt
        if self.use_depth:
            inputs["reference_depth"] = first["depth"]
            inputs["current_depth"] = current["depth"]
        actions, preview = self.infer(
            inputs,
            return_preview=data.get("return_preview") is True
        )
        if self.reference is None:
            # Only the initial pose is needed to compute subsequent relative states.
            self.reference = {"pose": first["pose"]} if self.cache_reference else first
        self.round += 1
        elapsed = time.perf_counter() - started
        chunk = actions.tolist()
        logging.info(
            "event=inference_finished episode=%d round=%d elapsed_s=%.3f actions=%s",
            self.episode,
            self.round,
            elapsed,
            chunk
        )
        response = {"status": "success", "action": chunk}
        if preview is not None:
            buffer = io.BytesIO()
            Image.fromarray(preview).save(
                buffer,
                format="PNG"
            )
            response["preview_png_hex"] = buffer.getvalue().hex()
        return response


def create_app(session: PolicySession) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

    @app.before_request
    def check_prediction_request():
        if request.endpoint not in ("reset", "predict"):
            return None
        if not session.ready:
            return jsonify(
                status="error",
                message="Model is not ready"
            ), 503
        if not isinstance(request.get_json(), dict):
            raise ValueError("Expected a JSON object")
        return None

    @app.get("/health")
    def health():
        return jsonify(
            status="success" if session.ready else "not_ready",
            ready=session.ready,
            metadata=session.policy.metadata
        ), 200 if session.ready else 503

    @app.post("/reset")
    def reset():
        return jsonify(session.reset(request.get_json().get("prompt")))

    @app.post("/predict")
    def predict():
        if session.episode == 0:
            return jsonify(
                status="error",
                message="Call /reset before /predict"
            ), 409
        return jsonify(session.predict(request.get_json()))

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(
            status="error",
            message=error.description
        ), error.code

    @app.errorhandler(KeyError)
    @app.errorhandler(TypeError)
    @app.errorhandler(ValueError)
    @app.errorhandler(OSError)
    def invalid_request(error):
        logging.warning(
            "event=invalid_request path=%s error=%s",
            request.path,
            error
        )
        return jsonify(
            status="error",
            message=str(error)
        ), 400

    @app.errorhandler(Exception)
    def inference_error(error):
        logging.exception("event=inference_failed")
        return jsonify(
            status="error",
            message="Inference failed; see server log"
        ), 500

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    boxuav_inference.add_policy_arguments(parser)
    parser.add_argument(
        "--port",
        type=int,
        default=8002
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    import jax

    from openpi.policies.boxuav_jax import create_policy
    from openpi.shared.jetson import enable_gpu_discovery

    enable_gpu_discovery()
    if jax.default_backend() != "gpu":
        raise RuntimeError("This server requires the JAX GPU backend")
    logging.info(
        "event=model_load_started checkpoint=%s",
        args.checkpoint_dir
    )
    started = time.perf_counter()
    session = PolicySession(create_policy(
        args.checkpoint_dir,
        tokenizer_path=args.tokenizer_path,
        machine=args.machine
    ))
    logging.info(
        "event=model_load_finished elapsed_s=%.3f",
        time.perf_counter() - started
    )
    session.warmup()
    app = create_app(session)
    logging.info(
        "event=model_ready address=http://127.0.0.1:%d",
        args.port
    )
    try:
        app.run(
            host="127.0.0.1",
            port=args.port,
            threaded=False,
            processes=1,
            debug=False,
            use_reloader=False,
            load_dotenv=False
        )
    finally:
        logging.info("event=server_stopped")


if __name__ == "__main__":
    main()
