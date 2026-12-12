import dataclasses

import numpy as np

from openpi import transforms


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


def _draw_box(
    image: np.ndarray,
    box: np.ndarray,
    thickness: int = 1
) -> np.ndarray:
    """Draw a red border outside the pixel xyxy box."""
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
            x1 - thickness
        ),
        min(
            width,
            x2 + thickness
        )
    )
    top, bottom = (
        max(
            0,
            y1 - thickness
        ),
        min(
            height,
            y2 + thickness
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
    Both boxes are required at training and inference. Training also supplies actions [H, 4]:
    [dx_body, dy_body, dz_body, dyaw], in meters and radians.
    """

    use_depth: bool = True
    depth_only: bool = False
    depth_min: float = 0.1
    depth_max: float = 30.0
    old_drawbox: bool = False

    def __post_init__(self):
        if self.depth_only and not self.use_depth:
            raise ValueError("depth_only requires use_depth=True.")
        if not 0 < self.depth_min < self.depth_max < np.inf:
            raise ValueError("Depth clipping requires 0 < depth_min < depth_max < infinity.")

    def __call__(
        self,
        data: dict
    ) -> dict:
        images = {key: _parse_image(data[key]) for key in ("reference_rgb", "current_rgb")}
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

        # ResizeImages will subsequently update these normalized boxes for its padding.
        for image_key, box_key in (("reference_rgb", "reference_box"), ("current_rgb", "target_box")):
            height, width = images[image_key].shape[:2]
            box = np.asarray(
                data[box_key],
                dtype=np.float32
            )
            if self.old_drawbox and not self.depth_only:
                images[image_key] = _draw_box(
                    images[image_key],
                    box,
                    thickness=6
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
