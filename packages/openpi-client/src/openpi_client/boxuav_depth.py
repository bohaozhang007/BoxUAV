"""Online Gym3600 depth estimation for the local evaluation client."""

from pathlib import Path

import numpy as np


class GymDepth:
    def __init__(
        self,
        weights: Path
    ):
        from ultralytics import YOLO

        self.model = YOLO(Path(weights).resolve(strict=True))
        if self.model.task != "depth":
            raise ValueError(f"Expected depth weights, got {self.model.task}")

    def predict_mm(
        self,
        rgb: np.ndarray
    ) -> np.ndarray:
        """Return an aligned uint16 millimeter map from one HWC uint8 RGB frame."""
        if (
            rgb.ndim != 3 or
            rgb.shape[-1] != 3 or
            rgb.dtype != np.uint8
        ):
            raise ValueError("Expected an HWC uint8 RGB frame")

        # Ultralytics accepts BGR arrays, as produced by cv2.imread in Gym3600.
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        result, = self.model.predict(
            bgr,
            imgsz=768,
            device=0,
            quantize="fp16",
            verbose=False
        )
        if not self.model.predictor.model.fp16:
            raise RuntimeError("Gym3600 depth inference requires FP16")
        meters = result.depth.data.cpu().numpy()
        if (
            meters.shape != rgb.shape[:2] or
            not np.isfinite(meters).all() or
            meters.min() <= 0
        ):
            raise ValueError("Expected positive finite depth aligned with the RGB frame")
        # Match Gym3600's saturating PNG conversion. Scale in float32 to avoid FP16 overflow.
        mm = np.rint(np.multiply(
            meters,
            1000,
            dtype=np.float32
        ))
        return np.clip(
            mm,
            1,
            np.iinfo(np.uint16).max
        ).astype(np.uint16)
