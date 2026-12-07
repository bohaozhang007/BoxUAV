"""Load the policy used by the BoxUAV evaluation server."""

import dataclasses
import json
from pathlib import Path

from openpi.policies import policy as _policy
from openpi.policies import policy_config
from openpi.training import config as training_config


def create_policy(checkpoint_dir: Path) -> _policy.Policy:
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    config = training_config.get_config("boxuav_pi05")
    metadata_path = checkpoint_dir / "assets" / "metadata.json"
    if metadata_path.is_file():
        saved = json.loads(metadata_path.read_text())["train_config"]
        if saved["name"] != config.name:
            raise ValueError(f"Expected {config.name} checkpoint, found {saved['name']}")
        data = saved["data"]
        config = dataclasses.replace(
            config,
            model=dataclasses.replace(
                config.model,
                **saved["model"]
            ),
            data=dataclasses.replace(
                config.data,
                repo_id=data["repo_id"],
                assets=dataclasses.replace(
                    config.data.assets,
                    assets_dir=str(checkpoint_dir / "assets"),
                    asset_id=data["assets"]["asset_id"]
                ),
                depth_min=data["depth_min"],
                depth_max=data["depth_max"]
            )
        )
    config = dataclasses.replace(
        config,
        policy_metadata={**(config.policy_metadata or {}), "use_depth": config.model.use_depth}
    )
    return policy_config.create_trained_policy(
        config,
        checkpoint_dir
    )
