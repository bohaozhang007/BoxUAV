"""Run Gym3600 episodes serially with python -m examples.boxuav.evaluate."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from itertools import groupby
import json
from operator import attrgetter
from pathlib import Path
import subprocess

from acquisition.bootstrap import ROOT
import imageio_ffmpeg
from openpi_client.boxuav_depth import GymDepth
from openpi_client.boxuav_http_client import DEFAULT_SERVER_URL

from .gym3600_simulator import Gym3600Simulator
from .gym3600_tasks import load_val_split
from .rollout import run_episode


def _write_json(
    path: Path,
    value: dict
):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(
        value,
        indent=2,
        allow_nan=False
    ) + "\n")
    temporary.replace(path)


def _encode_video(
    frame_dir: Path,
    video: Path,
    fps: int
):
    temporary = video.with_suffix(".tmp.mp4")
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-xerror",
                "-framerate", str(fps), "-i", str(frame_dir / "%06d.jpg"),
                "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ],
            check=True
        )
        temporary.replace(video)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    with ThreadPoolExecutor(max_workers=1) as video_worker:
        _evaluate(video_worker)


def _evaluate(video_worker: ThreadPoolExecutor):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val-split",
        type=Path,
        default=ROOT / "outputs/complete/demo2/gym_demo2_val600_20261208"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for this evaluation run"
    )
    boxes = parser.add_mutually_exclusive_group()
    boxes.add_argument(
        "--box-provider",
        metavar="MODULE",
        help="Use a custom local module providing get_box(rgb, first_box) in pixel xyxy"
    )
    boxes.add_argument(
        "--sam2-weights",
        type=Path,
        help="SAM 2.1 Hiera Small checkpoint (default: sam2.1_hiera_small.pt in the Torch Hub checkpoints directory)"
    )
    parser.add_argument(
        "--server-url",
        default=DEFAULT_SERVER_URL
    )
    parser.add_argument(
        "--depth-weights",
        type=Path,
        help="Defaults to the dataset's YOLO26n-depth weights or PointUAV/weights/yolo26n-depth.pt"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run only the first N episodes in manifest order"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100
    )
    args = parser.parse_args()
    if args.max_steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--limit and --max-steps must be positive")
    if args.box_provider:
        get_box = import_module(args.box_provider).get_box
    else:
        from .sam2_boxes import Sam2Boxes

        get_box = Sam2Boxes(args.sam2_weights).get_box
    configs, tasks = load_val_split(args.val_split)
    tasks = tasks[:args.limit]
    if not tasks:
        parser.error("The validation split contains no episodes")
    dataset_weights = tasks[0].episode_dir.parents[2] / "depth_yolo26n/yolo26n-depth.pt"
    weights = args.depth_weights or (dataset_weights if dataset_weights.is_file() else ROOT / "weights/yolo26n-depth.pt")
    depth = None

    def predict_depth_mm(rgb):
        nonlocal depth
        if depth is None:
            depth = GymDepth(weights)
        return depth.predict_mm(rgb)

    output = args.output.resolve()
    output.mkdir(parents=True)
    episodes = output / "episodes"
    episodes.mkdir()
    videos = output / "videos"
    videos.mkdir()
    video_jobs = []
    checkpoints = []
    successes = 0
    stops = Counter()
    for family, group in groupby(
        tasks,
        key=attrgetter("family")
    ):
        config = configs[family]
        # UnrealCV caches the scene assets per port. Keep each family on its own eval port.
        config["runtime"]["base_port"] = {"bolts": 10560, "balls": 10561}[family]
        with Gym3600Simulator(
            config,
            output / family
        ) as sim:
            for task in group:
                frame_dir = output / "frames" / task.episode_id
                result = run_episode(
                    sim,
                    task,
                    get_box,
                    frame_dir=frame_dir,
                    predict_depth_mm=predict_depth_mm,
                    server_url=args.server_url,
                    max_steps=args.max_steps
                )
                _write_json(
                    episodes / f"{task.episode_id}.json",
                    result
                )
                checkpoint = result["checkpoint"]
                if checkpoint not in checkpoints:
                    checkpoints.append(checkpoint)
                    print(
                        f"Checkpoint: {checkpoint}",
                        flush=True
                    )
                video_jobs.append(video_worker.submit(
                    _encode_video,
                    frame_dir,
                    videos / f"{task.episode_id}.mp4",
                    config["runtime"]["video_fps"]
                ))
                successes += int(result["success"])
                stops[result["stop_reason"]] += 1
                print(
                    f"[{stops.total()}/{len(tasks)}] {task.episode_id} {result['stop_reason']}",
                    flush=True
                )
    summary = {
        "checkpoints": checkpoints,
        "episodes": len(tasks),
        "successes": successes,
        "success_rate": successes / len(tasks),
        "stop_reasons": dict(stops),
    }
    _write_json(
        output / "summary.json",
        summary
    )
    # Only wait for pending encodes after the last episode and summary are saved.
    for job in video_jobs:
        job.result()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
