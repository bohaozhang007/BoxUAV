import dataclasses
import math

import numpy as np
from PIL import Image

from openpi import transforms
from openpi.models.model import IMAGE_RESOLUTION


def _parse_image(image) -> np.ndarray:
    """Accept uint8 RGB or LeRobot float [0, 1] images, in HWC or CHW layout."""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected a three-dimensional RGB image, got {image.shape}")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.moveaxis(
            image,
            0,
            -1
        )
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three RGB channels, got {image.shape}")
    if np.issubdtype(
        image.dtype,
        np.floating
    ):
        image = np.rint(
            np.clip(
                image,
                0,
                1
            ) * 255
        ).astype(np.uint8)
    return image


def _crop_rgb(
    image: np.ndarray,
    box: np.ndarray,
    scale: float
) -> np.ndarray:
    """Center a square on the original pixel xyxy box, padding outside the frame with black."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box.tolist()
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Expected a nonempty xyxy box within the image, got {box}")
    side = math.ceil(scale * max(
        x2 - x1,
        y2 - y1
    ))
    left = round((x1 + x2 - side) / 2)
    top = round((y1 + y2 - side) / 2)
    right, bottom = left + side, top + side
    if 0 <= left < right <= width and 0 <= top < bottom <= height:
        crop = Image.fromarray(image[top:bottom, left:right])
    else:
        # Pillow preserves the requested extent even when the crop crosses an edge.
        crop = Image.fromarray(image).crop((left, top, right, bottom))
    return np.asarray(crop.resize(
        IMAGE_RESOLUTION,
        resample=Image.Resampling.BILINEAR
    ))


def _draw_box(
    image: np.ndarray,
    box: np.ndarray
) -> np.ndarray:
    """Draw a one-pixel red border outside the pixel xyxy box."""
    image = image.copy()
    height, width = image.shape[:2]
    x1, y1 = np.floor(box[:2]).astype(int)
    x2, y2 = np.ceil(box[2:]).astype(int)
    x1, x2 = np.clip(
        [x1, x2],
        0,
        width
    )
    y1, y2 = np.clip(
        [y1, y2],
        0,
        height
    )
    left, right = (
        max(
            0,
            x1 - 1
        ),
        min(
            width,
            x2 + 1
        )
    )
    top, bottom = (
        max(
            0,
            y1 - 1
        ),
        min(
            height,
            y2 + 1
        )
    )
    image[top:y1, left:right] = (255, 0, 0)
    image[y2:bottom, left:right] = (255, 0, 0)
    image[y1:y2, left:x1] = (255, 0, 0)
    image[y1:y2, x2:right] = (255, 0, 0)
    return image


@dataclasses.dataclass(frozen=True)
class BoxUAVInputs(transforms.DataTransformFn):
    """Convert one raw sample for training or inference, before ResizeImages.

    Inputs: reference_rgb/current_rgb, reference_box/target_box in pixel xyxy, and state
    [x, y, z, yaw] relative to the initial pose, in meters and radians.
    With depth enabled, reference_depth/current_depth contain aligned meters in HW or HW1 layout.
    Setting 6 adds unmarked reference_crop/current_crop views before full-frame resizing.
    On a Setting 6 cache hit the policy omits reference_rgb and passes the normalized
    box from the padded reference frame as _cached_reference_box.
    Both boxes are required at training and inference. Training also supplies actions [H, 4]:
    [dx_body, dy_body, dz_body, dyaw], in meters and radians.
    """

    use_depth: bool = True
    depth_only: bool = False
    depth_min: float = 0.1
    depth_max: float = 30.0
    use_rgb_crop: bool = False
    rgb_crop_scale: float = 1.5

    def __post_init__(self):
        if self.depth_only and not self.use_depth:
            raise ValueError("depth_only requires use_depth=True.")
        if not 0 < self.depth_min < self.depth_max < np.inf:
            raise ValueError("Depth clipping requires 0 < depth_min < depth_max < infinity.")
        if self.use_rgb_crop and self.use_depth:
            raise ValueError("Setting 6 requires use_depth=False.")
        if self.use_rgb_crop and not 1 <= self.rgb_crop_scale < np.inf:
            raise ValueError("rgb_crop_scale must be finite and at least 1.")

    def __call__(
        self,
        data: dict
    ) -> dict:
        views = (
            ("reference_rgb", "reference_box", "reference_crop"),
            ("current_rgb", "target_box", "current_crop"),
        )
        cached_box = data.get("_cached_reference_box")
        if cached_box is not None:
            if (
                not self.use_rgb_crop or
                "reference_rgb" in data or
                "actions" in data
            ):
                raise ValueError("Cached reference boxes require current-only Setting 6 inference.")
            views = views[1:]

        images = {name: _parse_image(data[name]) for name, _, _ in views}
        if self.use_rgb_crop:
            for image_key, box_key, crop_key in views:
                images[crop_key] = _crop_rgb(
                    images[image_key],
                    np.asarray(data[box_key]),
                    self.rgb_crop_scale
                )
        inputs = {
            "image": images,
            "image_mask": dict.fromkeys(
                images,
                np.True_
            ),
            "state": np.asarray(
                data["state"],
                dtype=np.float32
            ),
            "prompt": data.get(
                "prompt",
                "Move to a position 3 meters from the object in the bounding box."
            ),
        }

        if cached_box is not None:
            inputs["reference_box"] = cached_box
        # Only boxes from raw images need normalization and subsequent padding.
        for image_key, box_key, _ in views:
            height, width = images[image_key].shape[:2]
            box = np.asarray(
                data[box_key],
                dtype=np.float32
            )
            inputs[box_key] = box / np.asarray(
                [width, height] * 2,
                dtype=np.float32
            )

        if self.use_depth:
            inputs["depth"] = {}
            for image_key, depth_key in (("reference_rgb", "reference_depth"), ("current_rgb", "current_depth")):
                depth = np.asarray(
                    data[depth_key],
                    dtype=np.float32
                )
                if depth.ndim == 2:
                    depth = depth[..., None]
                expected_shape = (*images[image_key].shape[:2], 1)
                if depth.shape != expected_shape:
                    raise ValueError(f"{depth_key} must have shape {expected_shape}, got {depth.shape}")
                valid = np.isfinite(depth) & (depth > 0)
                depth = np.clip(
                    np.where(
                        valid,
                        depth,
                        self.depth_max
                    ),
                    self.depth_min,
                    self.depth_max
                )
                log_depth = (np.log(depth) - np.log(self.depth_min)) / (
                    np.log(self.depth_max) - np.log(self.depth_min)
                )
                inputs["depth"][image_key] = (2 * log_depth - 1).astype(np.float32)

        if "actions" in data:
            inputs["actions"] = np.asarray(
                data["actions"],
                dtype=np.float32
            )
        return inputs


@dataclasses.dataclass(frozen=True)
class DrawBoxes(transforms.DataTransformFn):
    """Draw RGB boxes after ResizeImages has aligned images and normalized boxes."""

    enabled: bool = True

    def __call__(
        self,
        data: dict
    ) -> dict:
        if not self.enabled:
            return data
        for image_key, box_key in (("reference_rgb", "reference_box"), ("current_rgb", "target_box")):
            if (
                image_key == "reference_rgb" and
                image_key not in data["image"] and
                "current_crop" in data["image"] and
                box_key in data and
                data.get("depth") is None
            ):
                continue
            image = data["image"][image_key]
            height, width = image.shape[:2]
            box = np.asarray(
                data[box_key],
                dtype=np.float32
            ) * np.asarray(
                [width, height] * 2,
                dtype=np.float32
            )
            data["image"][image_key] = _draw_box(
                image,
                box
            )
        return data


@dataclasses.dataclass(frozen=True)
class BoxUAVOutputs(transforms.DataTransformFn):
    def __call__(
        self,
        data: dict
    ) -> dict:
        # Drop model padding; retain dx, dy, dz, and dyaw.
        return {"actions": np.asarray(data["actions"][..., :4])}
