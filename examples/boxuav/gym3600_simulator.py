"""Gym3600 rollout adapter. Put the PointUAV acquisition project on PYTHONPATH."""

import numpy as np
from acquisition.simulator import Simulator, png
from acquisition.trajectory import collision_check
from openpi_client.boxuav_geometry import action_target_pose

from .gym3600_tasks import GymTask


def _world_pose(measured: dict) -> np.ndarray:
    return np.array(
        [*measured["uav_position_cm"], measured["uav_rotation_pyr_deg"][1]],
        dtype=np.float64
    )


class Gym3600Simulator(Simulator):
    """Use the acquisition simulator's paused scene, fixed camera and lifecycle."""

    def reset_task(
        self,
        task: GymTask,
        objects: list[dict]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Restore an episode from its archived objects.json and measured start."""
        if task.family != self.cfg["campaign_family"]:
            raise ValueError(f"Episode {task.episode_id} belongs to the {task.family} scene")
        heights = {obj["actor"]: obj["center_cm"][2] for obj in objects}
        for obj in self.objects:
            actor = obj["actor"]
            if actor in self.target_by_actor:
                height = heights[actor]
                if abs(obj["center_cm"][2] - height) > 0.01:
                    # set_target_height expects meters relative to the loaded map.
                    offset = (height - self.baseline[actor]["center_cm"][2]) / 100.0
                    self.set_target_height(
                        actor,
                        offset
                    )
        self.set_pose({"position_cm": task.start_pose[:3], "yaw_deg": task.start_pose[3]})
        return self.observe()

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a settled RGB frame and its synchronized measured world pose."""
        before = self.pose()
        # Discard the first render after a pose change, as in Simulator.capture.
        png(
            self.client,
            "lit"
        )
        rgb = png(
            self.client,
            "lit"
        )
        after = self.pose()
        if before != after:
            raise RuntimeError("Camera moved while capturing RGB")
        return rgb, _world_pose(after)

    def step(
        self,
        action: np.ndarray
    ) -> np.ndarray:
        """Execute one body-frame delta and return the measured pose in cm/degrees."""
        current = _world_pose(self.pose())
        target = action_target_pose(
            current,
            action
        )
        scene = self.cfg["scene"]
        bounds = scene["interior_bounds_cm"]
        if np.any(target[:3] < bounds[:3]) or np.any(target[:3] > bounds[3:]):
            raise ValueError("Action leaves the room")
        # UnrealCV rejects scientific notation for yaw values close to zero.
        command = {"position_cm": target[:3], "yaw_deg": f"{target[3]:.6f}"}
        collision_check(
            [{"position_cm": current[:3]}, command],
            self.objects,
            scene,
            self.cfg["trajectory"]
        )
        return _world_pose(self.set_pose(command))
