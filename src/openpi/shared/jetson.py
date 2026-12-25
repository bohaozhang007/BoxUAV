"""Process-local device discovery adjustment for the pinned JAX on Jetson."""

from pathlib import Path


def has_jetson_gpu() -> bool:
    return Path("/dev/nvhost-gpu").exists()


def enable_gpu_discovery():
    # JAX 0.5.3 checks desktop/WSL device nodes before initializing CUDA.
    # JetPack 5 exposes the GPU under /dev/nvhost-gpu instead. Extend only
    # that presence check; actual CUDA initialization and version checks remain.
    if not has_jetson_gpu():
        return
    import jax
    from jax._src import hardware_utils

    if jax.__version__ != "0.5.3":
        raise RuntimeError("Revalidate Jetson device discovery before changing JAX versions.")
    paths = hardware_utils._NVIDIA_GPU_DEVICES
    if "/dev/nvhost-gpu" not in paths:
        paths.append("/dev/nvhost-gpu")
