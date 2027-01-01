from collections.abc import Sequence
import dataclasses
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


@dataclasses.dataclass
class _ReferenceCache:
    """The episode's prepared reference views, padded box and device tokens."""

    images: dict[str, np.ndarray]
    padded_box: np.ndarray
    features: dict


def _jax_batch(inputs: dict) -> dict:
    return jax.tree.map(
        lambda x: jnp.asarray(x)[np.newaxis, ...],
        inputs
    )


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        cache_reference_features: bool = True,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
            cache_reference_features: Reuse reference preprocessing and SigLIP tokens for JAX Demo3 Setting 6.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._encode_reference = None
        self._reference_cache: _ReferenceCache | None = None

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)
            if (
                cache_reference_features and
                self._metadata.get("demo") == 3 and
                self._metadata.get("setting") == 6
            ):
                self._encode_reference = nnx_utils.module_jit(model.encode_reference)

    @override
    def reset(self) -> None:
        """Start a new episode. The next inference establishes its reference."""
        self._reference_cache = None

    def _prepare_cached_inputs(
        self,
        data: dict
    ) -> tuple[dict, _ReferenceCache, bool]:
        """Reuse the first reference until reset(), regardless of later input frames."""
        cached = self._reference_cache
        if cached is not None:
            data.pop(
                "reference_rgb",
                None
            )
            data.pop(
                "reference_box",
                None
            )
            data["_cached_reference_box"] = cached.padded_box
            return self._input_transform(data), cached, True

        inputs = self._input_transform(data)
        # Both paths send only current pixels to the action sampler.
        names = ("reference_rgb", "reference_crop")
        images = {name: inputs["image"].pop(name) for name in names}
        reference = {
            "image": images,
            "image_mask": {name: inputs["image_mask"].pop(name) for name in names},
            "reference_box": inputs["reference_box"],
            "state": inputs["state"],
            "target_box": inputs["target_box"],
        }
        features = self._encode_reference(_model.Observation.from_dict(_jax_batch(reference)))
        cached = _ReferenceCache(
            images=images,
            padded_box=inputs["reference_box"].copy(),
            features=features
        )
        self._reference_cache = cached
        return inputs, cached, False

    @override
    def infer(
        self,
        obs: dict,
        *,
        noise: np.ndarray | None = None,
        return_input_images: bool = False,
    ) -> dict:  # type: ignore[misc]
        """With reference caching, supply the reference on the first call after reset().

        Later calls may omit reference_rgb and reference_box. Call reset() before
        changing the reference image or target within a session.
        """
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        sample_kwargs = dict(self._sample_kwargs)
        input_images = None
        if self._encode_reference is not None:
            inputs, cached, reference_cache_hit = self._prepare_cached_inputs(inputs)
            sample_kwargs["reference_features"] = cached.features
            if return_input_images:
                # Keep previews on the host and protect the cache from caller edits.
                input_images = {
                    "reference_rgb": cached.images["reference_rgb"].copy(),
                    "current_rgb": inputs["image"]["current_rgb"],
                    "reference_crop": cached.images["reference_crop"].copy(),
                    "current_crop": inputs["image"]["current_crop"],
                }
        else:
            inputs = self._input_transform(inputs)
            if return_input_images:
                input_images = inputs["image"]
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = _jax_batch(inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            import torch

            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        if input_images is not None:
            outputs["input_images"] = input_images
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        if self._encode_reference is not None:
            outputs["policy_timing"]["reference_cache_hit"] = reference_cache_hit
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
