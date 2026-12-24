"""Read BoxUAV validation episodes from disk in manifest order."""

from dataclasses import dataclass
import json
from pathlib import Path
from pathlib import PurePosixPath
from zipfile import ZipFile


@dataclass(frozen=True)
class GymTask:
    episode_id: str
    episode_dir: Path
    family: str
    target_actor: str
    target_height_offset_m: float
    # Measured world poses [x_cm, y_cm, z_cm, yaw_deg].
    start_pose: tuple[float, float, float, float]
    reference_endpoint: tuple[float, float, float, float]
    # Pixel xyxy, with exclusive right and bottom edges.
    first_box: tuple[int, int, int, int]
    prompt: str | None = None
    requested_descent_m: int = 0


def _pose(frame: dict) -> tuple[float, float, float, float]:
    x, y, z = frame["uav_position_cm"]
    return x, y, z, frame["uav_rotation_pyr_deg"][1]


def load_val_split(archive_path: Path) -> tuple[dict[str, dict], list[GymTask]]:
    """Return per-family simulator configs and tasks in split_manifest order."""
    root = Path(archive_path)
    if root.is_dir():
        manifest = json.loads((root / "split_manifest.json").read_bytes())
    else:
        with ZipFile(root) as archive:
            manifest_path, = (
                PurePosixPath(name) for name in archive.namelist()
                if PurePosixPath(name).name == "split_manifest.json"
            )
            manifest = json.loads(archive.read(str(manifest_path)))
        root = root.parent / manifest["source"]
    if manifest["split"] != "val":
        raise ValueError(f"Expected a validation split, found {manifest['split']!r}")
    configs = {}
    for family in manifest["families"]:
        config = json.loads((root / family / "config_snapshot.json").read_bytes())
        if "sources" in config:
            # Both demo2 batches use the same scene, camera and collision settings.
            snapshot = config["sources"]["gym3600_bolts_balls_20261205_val400"]
            config = json.loads((root / snapshot).read_bytes())
        configs[family] = config
    tasks = []
    for entry in manifest["episodes"]:
        episode = root / entry["path"]
        metadata = json.loads((episode / "metadata.json").read_bytes())
        frames = json.loads((episode / "captured_poses.json").read_bytes())
        frame_count = entry["frame_count"] if "frame_count" in entry else entry["frames"]
        if (
            metadata["episode_id"] != entry["episode_id"] or
            metadata["target"]["actor"] != entry["target_actor"] or
            len(frames) != frame_count or
            not frames
        ):
            raise ValueError(f"Episode does not match its manifest entry: {episode}")
        case = metadata["case"]
        height_offset = case.get(
            "target_height_offset_m",
            case.get(
                "bolt_height_offset_m",
                0.0
            )
        )
        left, top, right, bottom = frames[0]["target_image_bbox_xyxy_px"]
        task = GymTask(
            episode_id=entry["episode_id"],
            episode_dir=episode,
            family=entry["family"],
            target_actor=entry["target_actor"],
            target_height_offset_m=height_offset,
            start_pose=_pose(frames[0]),
            reference_endpoint=_pose(frames[-1]),
            first_box=(left, top, right + 1, bottom + 1)
        )
        tasks.append(task)
    return configs, tasks


def _demo3_pose(frame: dict) -> tuple[float, float, float, float]:
    x, y, z = frame["drone_position_world_m"]
    return x * 100, y * 100, z * 100, frame["drone_rotation_pyr_deg"][1]


def load_demo3_tasks(root: Path) -> list[GymTask]:
    """Read vehicle tasks with the requested descent fixed for each episode."""
    tasks = []
    for entry in json.loads((root / "episodes.json").read_bytes()):
        if entry["split"] != "val":
            raise ValueError(f"Expected a validation split, found {entry['split']!r}")
        episode = root / entry["episode"]
        metadata = json.loads((episode / "metadata.json").read_bytes())
        frames = [json.loads(line) for line in (episode / "frames.jsonl").read_bytes().splitlines() if line.strip()]
        if (
            metadata["episode_id"] != entry["episode_id"] or
            metadata["map_name"] != entry["map_name"] or
            metadata["target_vehicle_id"] != entry["target_vehicle_id"] or
            len(frames) != entry["frames"] or
            len(frames) < 2
        ):
            raise ValueError(f"Episode does not match its manifest entry: {episode}")

        descent = entry["start_height_m"] - entry["end_height_m"]
        requested_descent_m = round(descent)
        if abs(descent) < 0.5:
            prompt = "Approach the vehicle in the bounding box while maintaining altitude."
        else:
            prompt = f"Approach the vehicle in the bounding box while descending by {requested_descent_m} meters."
        task = GymTask(
            episode_id=entry["episode_id"],
            episode_dir=episode,
            family=entry["map_name"],
            target_actor=metadata["geometry"]["actor_name"],
            target_height_offset_m=0.0,
            start_pose=_demo3_pose(frames[0]),
            reference_endpoint=_demo3_pose(frames[-1]),
            first_box=tuple(frames[0]["vehicle_bbox_xyxy_px"]),
            prompt=prompt,
            requested_descent_m=requested_descent_m
        )
        tasks.append(task)
    return tasks
