"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

import dataclasses
from pathlib import Path

import numpy as np
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
from openpi.training.boxuav_dataset import BoxUAVDataset
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def compute_boxuav_stats(
    config: _config.TrainConfig,
    max_frames: int | None = None
):
    """Compute stats from the same state/action chunks used for training, without visual I/O."""
    assert isinstance(
        config.data,
        _config.BoxUAVDataConfig
    )
    dataset = BoxUAVDataset(
        config.data.data_dir,
        config.model.action_horizon,
        use_depth=False,
        demo3=config.data.demo3
    )
    indices = np.arange(len(dataset))
    if max_frames is not None and max_frames < len(indices):
        indices = np.random.default_rng(config.seed).choice(
            indices,
            size=max_frames,
            replace=False
        )

    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for start in tqdm.trange(
        0,
        len(indices),
        config.batch_size,
        desc="Computing BoxUAV stats"
    ):
        samples = [dataset.get_state_and_actions(int(index)) for index in indices[start : start + config.batch_size]]
        for key, running_stats in stats.items():
            # State: x/y/z/yaw. Actions: dx/dy/dz/dyaw.
            values = np.stack([sample[key][..., :4] for sample in samples]).astype(np.float64)
            running_stats.update(values)

    output_path = config.assets_dirs / (config.data.assets.asset_id or config.data.repo_id)
    normalize.save(
        output_path,
        {key: value.get_statistics() for key, value in stats.items()}
    )
    print(
        f"Wrote stats for {len(indices)} states and {len(indices) * config.model.action_horizon} action targets "
        f"(including terminal padding) to {output_path / 'norm_stats.json'}."
    )


def main(
    config_name: str,
    max_frames: int | None = None,
    *,
    demo3: bool = False,
    use_rgb_crop: bool = False,
    data_dir: Path | None = None
):
    """For Demo3 Setting 6 use --demo3 --use-rgb-crop and optionally --data-dir PATH_TO_TRAIN."""
    if max_frames is not None and max_frames < 2:
        raise ValueError("max_frames must be at least 2.")
    config = _config.get_config(
        config_name,
        demo3=demo3,
        use_rgb_crop=use_rgb_crop
    )
    if data_dir is not None:
        if not demo3:
            raise ValueError("--data-dir requires --demo3.")
        config = dataclasses.replace(
            config,
            data=dataclasses.replace(
                config.data,
                data_dir=str(data_dir.expanduser().resolve())
            )
        )
    if isinstance(
        config.data,
        _config.BoxUAVDataConfig
    ):
        # Avoid image transforms and tokenizer initialization when only numeric stats are needed.
        compute_boxuav_stats(
            config,
            max_frames
        )
        return

    data_config = config.data.create(config.assets_dirs, config.model)

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model, config.num_workers, max_frames
        )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

    output_path = config.assets_dirs / data_config.repo_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    tyro.cli(main)
