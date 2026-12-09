"""Check actual JAX GPU execution before loading the BoxUAV checkpoint."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from openpi.shared.jetson import enable_gpu_discovery


def main():
    enable_gpu_discovery()
    devices = jax.devices()
    if not devices or any(device.platform != "gpu" for device in devices):
        raise RuntimeError(f"Expected GPU devices, got {devices}")
    print(
        json.dumps(
            {"jax": jax.__version__, "devices": [str(device) for device in devices]},
            indent=2
        ),
        flush=True
    )

    matrix = jnp.ones(
        (128, 128),
        dtype=jnp.bfloat16
    )
    multiply = jax.jit(lambda x: x @ x)
    start = time.perf_counter()
    product = multiply(matrix).block_until_ready()
    np.testing.assert_allclose(
        np.asarray(
            product,
            dtype=np.float32
        ),
        128.0
    )
    print(
        f"BF16 JIT matmul passed ({time.perf_counter() - start:.3f}s including compilation)",
        flush=True
    )

    pixels = jnp.ones(
        (1, 8, 8, 3),
        dtype=jnp.bfloat16
    )
    kernel = jnp.ones(
        (3, 3, 3, 8),
        dtype=jnp.bfloat16
    )

    @jax.jit
    def convolve(
        image,
        weights
    ):
        return jax.lax.conv_general_dilated(
            image,
            weights,
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC")
        )

    output = convolve(
        pixels,
        kernel
    ).block_until_ready()
    np.testing.assert_allclose(
        np.asarray(
            output,
            dtype=np.float32
        ),
        27.0
    )
    print(
        "BF16 JIT convolution passed",
        flush=True
    )


if __name__ == "__main__":
    main()
