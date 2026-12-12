from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gzip
import hashlib
import json
import logging
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

_IMAGE_VALIDATION = "pillow_load_v1"


def _validate_image(path: Path) -> None:
    # Opening a JPEG only reads its header. Decode the pixels to catch truncated files.
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


@dataclasses.dataclass(frozen=True)
class _Episode:
    path: Path
    frames: list[dict[str, str]]
    target_id: int | None
    states: np.ndarray
    actions: np.ndarray
    boxes: np.ndarray | None = None
    prompt: str | None = None


def _read_episode(
    path: Path,
    *,
    demo3: bool = False,
    validate_images: bool = True
) -> _Episode:
    metadata = json.loads((path / "metadata.json").read_text())
    if demo3:
        frames = [json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines() if line.strip()]
    else:
        frames = json.loads((path / "captured_poses.json").read_text())
    length = len(frames)
    if length < 2 or length != metadata["frame_count"]:
        raise ValueError(f"{path}: expected at least two frames matching metadata.frame_count")
    if [frame["frame_index"] for frame in frames] != list(range(length)):
        raise ValueError(f"{path}: frame indices must be consecutive and start at zero")

    # Use measured poses, rather than the planned action_to_next values.
    position = np.asarray(
        [frame["drone_position_world_m" if demo3 else "uav_position_cm"] for frame in frames],
        dtype=np.float64
    ) * (1.0 if demo3 else 0.01)
    yaw = np.deg2rad(
        np.asarray(
            [frame["drone_rotation_pyr_deg" if demo3 else "uav_rotation_pyr_deg"][1] for frame in frames],
            dtype=np.float64
        )
    )
    if (
        position.shape != (length, 3) or
        not np.isfinite(position).all() or
        not np.isfinite(yaw).all()
    ):
        raise ValueError(f"{path}: invalid measured positions or yaw")

    # PointUAV convention: state relative to the first position and first yaw, in meters/radians.
    relative_position = position - position[0]
    initial_cos, initial_sin = np.cos(yaw[0]), np.sin(yaw[0])
    states = np.zeros(
        (length, 4),
        dtype=np.float64
    )
    states[:, 0] = initial_cos * relative_position[:, 0] + initial_sin * relative_position[:, 1]
    states[:, 1] = -initial_sin * relative_position[:, 0] + initial_cos * relative_position[:, 1]
    states[:, 2] = relative_position[:, 2]
    states[:, 3] = (yaw - yaw[0] + np.pi) % (2 * np.pi) - np.pi

    # Each action is expressed in that frame's yaw-local axes: forward, right, up.
    displacement = np.diff(
        states[:, :3],
        axis=0
    )
    cos_yaw, sin_yaw = np.cos(states[:-1, 3]), np.sin(states[:-1, 3])
    actions = np.zeros(
        (length, 4),
        dtype=np.float64
    )
    actions[:-1, 0] = cos_yaw * displacement[:, 0] + sin_yaw * displacement[:, 1]
    actions[:-1, 1] = -sin_yaw * displacement[:, 0] + cos_yaw * displacement[:, 1]
    actions[:-1, 2] = displacement[:, 2]
    actions[:-1, 3] = (np.diff(states[:, 3]) + np.pi) % (2 * np.pi) - np.pi

    boxes = None
    prompt = None
    if demo3:
        boxes = np.asarray(
            [frame["vehicle_bbox_xyxy_px"] for frame in frames],
            dtype=np.float32
        )
        if (
            boxes.shape != (length, 4) or
            not np.isfinite(boxes).all() or
            np.any(boxes < 0) or
            np.any(boxes[:, 2:] <= boxes[:, :2])
        ):
            raise ValueError(f"{path}: invalid vehicle boxes")
        # Validate once when building the persistent episode list.
        if validate_images:
            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(
                    _validate_image,
                    (path / frame["image"] for frame in frames)
                ))
        descent = position[0, 2] - position[-1, 2]
        if abs(descent) < 0.5:
            prompt = "Approach the vehicle in the bounding box while maintaining altitude."
        else:
            prompt = f"Approach the vehicle in the bounding box while descending by {round(descent)} meters."
        image_frames = [{"rgb": frame["image"]} for frame in frames]
    else:
        for frame in frames:
            frame.setdefault(
                "depth",
                f"{Path(frame['rgb']).with_suffix('')}_depth.png"
            )
        image_frames = [{key: frame[key] for key in ("rgb", "depth", "mask")} for frame in frames]

    return _Episode(
        path=path,
        frames=image_frames,
        target_id=None if demo3 else metadata["target"]["instance_id"],
        states=states.astype(np.float32),
        actions=actions.astype(np.float32),
        boxes=boxes,
        prompt=prompt,
    )


def _read_rgb(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return np.array(
                image.convert("RGB"),
                dtype=np.uint8
            )
    except OSError as exc:
        raise OSError(f"Failed to decode {path}: {exc}") from exc


def _read_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".png":
        # Demo2 stores predicted depth as uint16 millimeters; downstream transforms expect meters.
        with Image.open(path) as image:
            return np.asarray(
                image,
                dtype=np.float32
            ) * 0.001
    with np.load(path) as data:
        return data["depth_m"].astype(np.float32)


def _read_box(
    path: Path,
    target_id: int
) -> np.ndarray:
    with gzip.open(
        path,
        "rt",
        encoding="utf-8"
    ) as file:
        annotations = json.load(file)["annotations"]
    boxes = [annotation["bbox"] for annotation in annotations if annotation["instance_id"] == target_id]
    if len(boxes) != 1:
        raise ValueError(f"{path}: expected one box for target instance {target_id}, got {len(boxes)}")
    box = np.asarray(
        boxes[0],
        dtype=np.float32
    )
    if (
        box.shape != (4,) or
        not np.isfinite(box).all() or
        np.any(box[2:] <= 0)
    ):
        raise ValueError(f"{path}: invalid target bbox {box}")
    box[2:] += box[:2]  # COCO pixel xywh -> pixel xyxy.
    return box


class BoxUAVDataset:
    """Read local episode samples before BoxUAVInputs; every frame is a training sample.

    Actions are [dx_body, dy_body, dz_body, dyaw], in meters/radians.
    The terminal action is [0, 0, 0, 0]; chunk padding repeats it and remains supervised.
    RGB, depth in meters, and pixel xyxy boxes are returned at their original resolution.
    Demo3 reuses valid_episodes.json; after editing the data, remove it and recompute norm stats.
    """

    def __init__(
        self,
        data_dir: str | Path,
        action_horizon: int,
        *,
        use_depth: bool = True,
        demo3: bool = False
    ):
        if action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if demo3 and use_depth:
            raise ValueError("Demo3 has no depth; use setting1 with use_depth=False")
        data_dir = Path(data_dir).expanduser().resolve()
        split_manifest_path = data_dir / "split_manifest.json"
        cached_manifest = None
        cache_path = data_dir / "valid_episodes.json"
        if demo3:
            manifest_bytes = (data_dir / "episodes.json").read_bytes()
            manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
            manifest = json.loads(manifest_bytes)
            if cache_path.is_file():
                cached_manifest = json.loads(cache_path.read_text())
                if cached_manifest.get("image_validation") != _IMAGE_VALIDATION:
                    raise ValueError(f"{cache_path}: missing full image validation; remove cache and recompute norm stats")
                if cached_manifest["manifest_sha256"] != manifest_hash:
                    raise ValueError(f"{cache_path}: episodes.json changed; remove this cache and recompute norm stats")
                manifest = cached_manifest["episodes"]
            episode_paths = [data_dir / entry["episode"] for entry in manifest]
        elif split_manifest_path.is_file():
            manifest = json.loads(split_manifest_path.read_text())
            episode_paths = [data_dir / entry["path"] for entry in manifest["episodes"]]
        else:
            manifest = json.loads((data_dir / "episodes_manifest.json").read_text())
            # Legacy episode_path values refer to the acquisition machine; rebuild local paths.
            episode_paths = [data_dir / "episodes" / entry["episode_id"] for entry in manifest]
        if not episode_paths:
            raise ValueError(f"{data_dir}: episode manifest is empty")
        self._action_horizon = action_horizon
        self._use_depth = use_depth
        self._episodes = []
        self._index = []
        self.skipped_episodes: dict[str, str] = {}
        if cached_manifest is not None:
            self.skipped_episodes = cached_manifest["skipped_episodes"]
            cached_lengths = {entry["episode"]: entry["frames"] for entry in manifest}
            logging.info(
                "Reusing %s: %d valid episodes, %d skipped; no image file checks.",
                cache_path,
                len(episode_paths),
                len(self.skipped_episodes)
            )
        for episode_path in episode_paths:
            try:
                episode = _read_episode(
                    episode_path,
                    demo3=demo3,
                    validate_images=cached_manifest is None
                )
                relative_path = episode_path.relative_to(data_dir).as_posix() if cached_manifest is not None else None
                if cached_manifest is not None and len(episode.frames) != cached_lengths[relative_path]:
                    raise ValueError(f"{episode_path}: frame count differs from valid_episodes.json")
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                if not demo3:
                    raise
                if cached_manifest is not None:
                    raise ValueError(
                        f"{episode_path}: cached episode could not be loaded; "
                        f"remove {cache_path} and recompute norm stats"
                    ) from exc
                self.skipped_episodes[episode_path.name] = str(exc)
                logging.warning(
                    "Skipping demo3 episode %s: %s",
                    episode_path.name,
                    exc
                )
                continue
            episode_index = len(self._episodes)
            self._episodes.append(episode)
            self._index.extend((episode_index, frame_index) for frame_index in range(len(episode.frames)))
        if not self._index:
            raise ValueError(f"{data_dir}: no valid episodes")
        if demo3 and cached_manifest is None:
            valid_manifest = {
                "manifest_sha256": manifest_hash,
                "image_validation": _IMAGE_VALIDATION,
                "episodes": [
                    {"episode": episode.path.relative_to(data_dir).as_posix(), "frames": len(episode.frames)}
                    for episode in self._episodes
                ],
                "skipped_episodes": self.skipped_episodes,
            }
            # Publish atomically so another process never reads a partial manifest.
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=data_dir,
                prefix=".valid_episodes_",
                suffix=".tmp",
                delete=False
            ) as file:
                json.dump(
                    valid_manifest,
                    file,
                    indent=2
                )
            Path(file.name).replace(cache_path)
            logging.info(
                "Saved %s: %d valid episodes, %d skipped.",
                cache_path,
                len(self._episodes),
                len(self.skipped_episodes)
            )

    def __len__(self) -> int:
        return len(self._index)

    def get_state_and_actions(
        self,
        index: int
    ) -> dict:
        """Get the training state/action chunk without reading images, depth, or masks."""
        episode_index, frame_index = self._index[index]
        episode = self._episodes[episode_index]
        action_indices = np.minimum(
            frame_index + np.arange(self._action_horizon),
            len(episode.actions) - 1
        )
        return {
            "state": episode.states[frame_index].copy(),
            "actions": episode.actions[action_indices],
        }

    def __getitem__(
        self,
        index: int
    ) -> dict:
        episode_index, frame_index = self._index[index]
        episode = self._episodes[episode_index]
        reference, current = episode.frames[0], episode.frames[frame_index]
        sample = {
            **self.get_state_and_actions(index),
            "reference_rgb": _read_rgb(episode.path / reference["rgb"]),
            "current_rgb": _read_rgb(episode.path / current["rgb"]),
        }
        if episode.boxes is not None:
            sample["reference_box"] = episode.boxes[0].copy()
            sample["target_box"] = episode.boxes[frame_index].copy()
        else:
            sample["reference_box"] = _read_box(
                episode.path / reference["mask"],
                episode.target_id
            )
            sample["target_box"] = _read_box(
                episode.path / current["mask"],
                episode.target_id
            )
        if episode.prompt is not None:
            sample["prompt"] = episode.prompt
        if self._use_depth:
            sample["reference_depth"] = _read_depth(episode.path / reference["depth"])
            sample["current_depth"] = _read_depth(episode.path / current["depth"])
        return sample
