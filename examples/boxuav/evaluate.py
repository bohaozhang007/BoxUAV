"""Evaluate BoxUAV on Gym3600 or demo3 outdoor scenes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from itertools import groupby
import json
import multiprocessing
from operator import attrgetter
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

from openpi_client.boxuav_http_client import DEFAULT_SERVER_URL

from .demo3_simulator import Demo3Simulator
from .demo3_simulator import local_demo3_simulator
from .gym3600_tasks import load_demo3_tasks
from .gym3600_tasks import load_val_split
from .rollout import run_episode

try:
    import imageio_ffmpeg
except ModuleNotFoundError:
    import acquisition.bootstrap  # noqa: F401 - adds PointUAV's vendored ffmpeg to sys.path
    import imageio_ffmpeg


def _write_json(
    path: Path,
    value: dict
):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo3",
        action="store_true",
        help="Evaluate RGB-only outdoor vehicle tasks using the local TJK simulator"
    )
    parser.add_argument(
        "--preloaded",
        action="store_true",
        help="With --demo3, connect to already paused maps with their fleets loaded"
    )
    parser.add_argument(
        "--unrealcv-port",
        type=int,
        default=10560,
        help="Demo3 local base port. Worker i uses base + 2*i for ModularNeighborhood and the next port for DowntownWest."
    )
    parser.add_argument(
        "--val-split",
        type=Path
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
        default=DEFAULT_SERVER_URL,
        help="Base VLA URL. Worker i uses the base port plus i."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="Number of independent simulator processes (default: 4 for demo2, 2 for demo3, capped by episode count)"
    )
    parser.add_argument(
        "--worker-id",
        type=int,
        help="Run only this zero-based worker, instead of launching all workers"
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
    if args.preloaded and not args.demo3:
        parser.error("--preloaded requires --demo3")
    if args.demo3:
        if args.depth_weights is not None:
            parser.error("--demo3 only supports RGB, omit --depth-weights")
        configs = {}
        if args.preloaded:
            default_split = Path(__file__).resolve().parents[3] / "data/demo3/val"
        else:
            from acquisition.bootstrap import ROOT

            default_split = ROOT / "outputs/complete/outdoor_combined6600_20261211/split_6600_600_20261211/val"
        tasks = load_demo3_tasks(args.val_split or default_split)
    else:
        from acquisition.bootstrap import ROOT

        configs, tasks = load_val_split(args.val_split or ROOT / "outputs/complete/demo2/gym_demo2_val600_20261208")
    tasks = tasks[:args.limit]
    if args.num_workers is None:
        args.num_workers = min(
            2 if args.demo3 else 4,
            len(tasks)
        )
    if not 1 <= args.num_workers <= len(tasks):
        parser.error(f"--num-workers must be between 1 and {len(tasks)}")
    if args.demo3 and (args.unrealcv_port < 1 or args.unrealcv_port + 2 * args.num_workers - 1 > 65535):
        parser.error("--unrealcv-port must leave room for two ports per worker")
    if args.worker_id is not None and not 0 <= args.worker_id < args.num_workers:
        parser.error("--worker-id must be in [0, num-workers)")
    run_worker = partial(
        _run_worker,
        args=args,
        configs=configs,
        tasks=tasks
    )
    if args.num_workers == 1:
        run_worker(0)
        return

    output = args.output.resolve()
    url = urlsplit(args.server_url)
    if url.port is None or url.port + args.num_workers - 1 > 65535:
        parser.error("Parallel evaluation requires an explicit base port with room for all workers")
    if args.worker_id is None:
        output.mkdir(parents=True)
        with ProcessPoolExecutor(
            max_workers=args.num_workers,
            mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = [pool.submit(
                run_worker,
                i
            ) for i in range(args.num_workers)]
            for job in jobs:
                job.result()
    else:
        run_worker(args.worker_id)

    # For separately launched workers, the last one to finish reports the total.
    summaries = [output / f"worker_{i}" / "summary.json" for i in range(args.num_workers)]
    if not all(path.is_file() for path in summaries):
        return
    stops = Counter()
    successes = 0
    checkpoints = []
    for path in summaries:
        summary = json.loads(path.read_bytes())
        successes += summary["successes"]
        stops.update(summary["stop_reasons"])
        for checkpoint in summary["checkpoints"]:
            if checkpoint not in checkpoints:
                checkpoints.append(checkpoint)
    _report(
        output,
        "Total",
        checkpoints,
        successes,
        stops
    )


def _run_worker(
    worker_id,
    *,
    args,
    configs,
    tasks
):
    with ThreadPoolExecutor(max_workers=1) as video_worker:
        _evaluate(
            args,
            worker_id,
            configs,
            tasks[worker_id::args.num_workers],
            video_worker
        )


@contextmanager
def _preloaded_demo3_simulator(
    family: str,
    port: int
):
    from unrealcv import Client

    client = Client(("127.0.0.1", port))
    try:
        client.connect()
        if not client.isconnected():
            raise ConnectionError(f"Cannot connect to {family} on UnrealCV port {port}")
        yield Demo3Simulator(
            client,
            family
        )
    finally:
        client.disconnect()


def _evaluate(
    args,
    worker_id,
    configs,
    tasks,
    video_worker
):
    if args.box_provider:
        get_box = import_module(args.box_provider).get_box
    else:
        from .sam2_boxes import Sam2Boxes

        get_box = Sam2Boxes(args.sam2_weights).get_box
    if args.demo3:
        # Group only after applying the manifest limit and assigning each worker's tasks.
        tasks.sort(key=attrgetter("family"))
    depth = None

    def predict_depth_mm(rgb):
        nonlocal depth
        if depth is None:
            from acquisition.bootstrap import ROOT
            from openpi_client.boxuav_depth import GymDepth

            dataset_weights = tasks[0].episode_dir.parents[2] / "depth_yolo26n/yolo26n-depth.pt"
            weights = args.depth_weights or (
                dataset_weights if dataset_weights.is_file() else ROOT / "weights/yolo26n-depth.pt"
            )
            depth = GymDepth(weights)
        return depth.predict_mm(rgb)

    output = args.output.resolve()
    server_url = args.server_url
    if args.num_workers > 1:
        output = output / f"worker_{worker_id}"
        url = urlsplit(server_url)
        host = url.netloc.rpartition(":")[0]
        server_url = url._replace(netloc=f"{host}:{url.port + worker_id}").geturl()
    label = f"Worker {worker_id}"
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
        if args.demo3:
            port = args.unrealcv_port + 2 * worker_id + {"ModularNeighborhood": 0, "DowntownWest": 1}[family]
            open_simulator = _preloaded_demo3_simulator if args.preloaded else local_demo3_simulator
            simulator = open_simulator(
                family,
                port
            )
            fps = 5  # demo3 logical_control_dt_s = 0.2
        else:
            from .gym3600_simulator import Gym3600Simulator

            config = configs[family]
            # UnrealCV caches the scene assets per port. Keep each family on its own eval port.
            config["runtime"]["base_port"] = {"bolts": 10560, "balls": 10561}[family] + 2 * worker_id
            simulator = Gym3600Simulator(
                config,
                output / family
            )
            fps = config["runtime"]["video_fps"]
        with simulator as sim:
            for task in group:
                frame_dir = output / "frames" / task.episode_id
                result = run_episode(
                    sim,
                    task,
                    get_box,
                    demo3=args.demo3,
                    frame_dir=frame_dir,
                    predict_depth_mm=None if args.demo3 else predict_depth_mm,
                    server_url=server_url,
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
                        f"[{label}] {server_url} {checkpoint}",
                        flush=True
                    )
                video_jobs.append(video_worker.submit(
                    _encode_video,
                    frame_dir,
                    videos / f"{task.episode_id}.mp4",
                    fps
                ))
                successes += int(result["success"])
                stops[result["stop_reason"]] += 1
                print(
                    f"[{label} {stops.total()}/{len(tasks)}] {task.episode_id} {result['stop_reason']}",
                    flush=True
                )
    _report(
        output,
        label,
        checkpoints,
        successes,
        stops
    )
    for job in video_jobs:
        job.result()


def _report(
    output,
    label,
    checkpoints,
    successes,
    stops
):
    total = stops.total()
    summary = {
        "checkpoints": checkpoints,
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total,
        "stop_reasons": dict(stops),
    }
    _write_json(
        output / "summary.json",
        summary
    )
    print(
        f"[{label}] SR = {successes}/{total} ({successes / total:.2%})",
        flush=True
    )
    print(
        json.dumps(summary),
        flush=True
    )


if __name__ == "__main__":
    main()
