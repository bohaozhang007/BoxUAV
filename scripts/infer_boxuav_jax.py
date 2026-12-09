"""Run a synthetic setting1 observation locally; no vehicle commands are sent."""

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import jax
import numpy as np

from openpi.models.tokenizer import PALIGEMMA_TOKENIZER_PATHS
from openpi.policies.boxuav_jax import create_policy
from openpi.shared.jetson import enable_gpu_discovery


def main():
    enable_gpu_discovery()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--machine",
        choices=tuple(PALIGEMMA_TOKENIZER_PATHS),
        default=os.environ.get("OPENPI_MACHINE") or "dji",
        help="Tokenizer resource preset (default: OPENPI_MACHINE or dji)."
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        help="Override the tokenizer resource path."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=2
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU backend is required; refusing a CPU-only smoke test.")
    start = time.perf_counter()
    print(
        "Loading setting1 checkpoint...",
        flush=True
    )
    policy = create_policy(
        args.checkpoint_dir,
        tokenizer_path=args.tokenizer_path,
        machine=args.machine
    )
    print(
        f"Loaded in {time.perf_counter() - start:.3f}s",
        flush=True
    )
    rng = np.random.default_rng(42)
    frame = rng.integers(
        0,
        256,
        size=(224, 224, 3),
        dtype=np.uint8
    )
    observation = {
        "reference_rgb": frame,
        "current_rgb": frame.copy(),
        "reference_box": np.asarray([56, 56, 168, 168]),
        "target_box": np.asarray([56, 56, 168, 168]),
        "state": np.zeros(
            4,
            dtype=np.float32
        ),
    }
    for index in range(args.runs):
        start = time.perf_counter()
        result = policy.infer(observation)
        actions = np.asarray(result["actions"])
        seconds = time.perf_counter() - start
        expected_shape = (policy.metadata["action_horizon"], 4)
        if actions.shape != expected_shape or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid actions: shape={actions.shape}, values={actions}")
        print(
            json.dumps({
                "run": index + 1,
                "wall_seconds": seconds,
                "actions": actions.tolist(),
                "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "synthetic_observation": True,
            }),
            flush=True
        )
    unwanted = [name for name in ("torch", "transformers", "lerobot", "tensorflow", "wandb") if name in sys.modules]
    if unwanted:
        raise RuntimeError(f"Unexpected inference dependencies imported: {unwanted}")
    print(
        "PASS: finite action chunk on GPU; no training/PyTorch dependencies imported.",
        flush=True
    )


if __name__ == "__main__":
    main()
