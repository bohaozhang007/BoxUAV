"""Demo3 rollouts on a local or preloaded UnrealCV map."""

from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from openpi_client.boxuav_geometry import action_target_pose
from PIL import Image

from .gym3600_tasks import GymTask


def _checked_batch(
    sim,
    commands
):
    replies = sim.request(commands)
    if len(replies) != len(commands):
        raise RuntimeError("Incomplete UnrealCV fleet batch")
    for command, reply in zip(
        commands,
        replies,
        strict=True
    ):
        if not isinstance(
            reply,
            str
        ) or reply.lower().startswith("error"):
            raise RuntimeError(f"UnrealCV failed for {command}: {reply}")
    return replies


@contextmanager
def local_demo3_simulator(
    map_name: str,
    port: int,
    *,
    fleet_version: str | None = "pointfleet-v1"
):
    if map_name == "DJI_Park":
        if fleet_version != "DJI_Park":
            raise ValueError(f"Unsupported park fleet version: {fleet_version}")
        park = str(Path(__file__).resolve().parents[3] / "DJI-Park/demo3")
        if park not in sys.path:
            sys.path.insert(
                0,
                park
            )
        from park_fleet import park_simulator  # noqa: PLC0415 - local DJI-Park installation

        with park_simulator(port) as camera:
            yield camera
        return

    from acquisition.bootstrap import ROOT  # noqa: PLC0415 - local TJK installation only

    # The standalone collector imports its sibling modules by name.
    app = str(ROOT / "TJK_Standalone_Linux/app")
    if app not in sys.path:
        sys.path.insert(
            0,
            app
        )
    if fleet_version is not None:
        # tjk_paths resolves the executable at import time. Use the same build
        # and asset pack as the multi-vehicle collector.
        os.environ.setdefault(
            "TJK_CONFIG",
            str(ROOT / "scene/vehicles/preview.json")
        )
        import diverse_fleet  # noqa: PLC0415 - requires the asset runtime configuration
        from tjk_paths import SIMULATOR_EXE  # noqa: PLC0415

        if fleet_version != diverse_fleet.VERSION:
            raise ValueError(f"Unsupported Demo3 fleet version: {fleet_version}")
        pak = SIMULATOR_EXE.parents[2] / "Content/Paks/PointFleet_P.pak"
        if not pak.is_file():
            raise FileNotFoundError(f"Missing Demo3 assets at {pak}. Check TJK_CONFIG.")
        fleet = diverse_fleet.DiverseFleet
    else:
        from fixed_fleet import FixedFleet  # noqa: PLC0415 - legacy TJK runtime
        from modular_fleet import ModularFleet  # noqa: PLC0415

        fleet = {"DowntownWest": FixedFleet, "ModularNeighborhood": ModularFleet}[map_name]

    from simulator import Simulator  # noqa: PLC0415 - requires the configured TJK runtime

    print(
        f"Loading {map_name} and {fleet.__name__} on UnrealCV port {port}",
        flush=True
    )
    sim = Simulator(
        port=port,
        map_name=map_name,
        width=1440,
        fov=70.59,
        require_new=True
    )
    try:
        sim.fixed_fleet = fleet(sim)
        sim.request("vset /action/game/pause")
        # Spawning vehicles with cameras can change the independent camera ID.
        sim.refresh_camera()
        warmup = 100 if map_name == "DowntownWest" else 0
        if fleet_version is not None:
            sim.request("vrun r.SceneRenderTargetResizeMethod 2")
            warmup = 10
            if map_name == "DowntownWest":
                # Auto-exposure retains the first view across episodes. Start
                # both workers at the collector's DowntownWest_003094 view.
                sim.camera_pose(
                    [-36.21242, 189.31516, 39.86],
                    [-45.0, 0.352, 0.0]
                )
                for _ in range(180):
                    sim.request(f"vget /camera/{sim.camera}/lit bmp")
        yield Demo3Simulator(
            sim.api.client,
            map_name,
            camera_id=sim.camera,
            warmup_frames=warmup,
            fleet=sim.fixed_fleet if fleet_version is not None else None
        )
    finally:
        sim.close()


class Demo3Simulator:
    """Control a free camera co-located with the drone, as in demo3."""

    def __init__(
        self,
        client,
        map_name: str,
        camera_id: int = 0,
        warmup_frames: int = 0,
        fleet=None
    ):
        self.client = client
        self.map_name = map_name
        self.camera = f"/camera/{camera_id}"
        self.warmup_frames = warmup_frames
        self.fleet = fleet

    def _request(
        self,
        command: str
    ):
        response = self.client.request(command)
        if response is None or (isinstance(
            response,
            str
        ) and response.lower().startswith("error")):
            raise RuntimeError(f"UnrealCV failed for {command}: {response}")
        return response

    def _restore_fixed_vehicle(
        self,
        task: GymTask,
        geometry: dict
    ):
        actor = f"/object/{task.target_actor}"
        # Map-native cars are static. Only restore the spawned car's frozen pose.
        position = np.asarray(geometry["actor_position_world_m"]) * 100
        if not geometry.get("native_map_actor"):
            x, y, z = position
            pitch, yaw, roll = geometry["actor_rotation_pyr_deg"]
            self._request(f"vset {actor}/location {x:.6f} {y:.6f} {z:.6f}")
            self._request(f"vset {actor}/rotation {pitch:.6f} {yaw:.6f} {roll:.6f}")
        measured = np.asarray(
            self._request(f"vget {actor}/location").split(),
            dtype=np.float64
        )
        if measured.shape != (3,) or not np.allclose(
            measured,
            position,
            atol=2.0,
            rtol=0.0
        ):
            raise RuntimeError(f"Vehicle position mismatch for {task.target_actor}: {measured} cm")

    def reset_task(
        self,
        task: GymTask
    ) -> tuple[np.ndarray, np.ndarray]:
        if task.family != self.map_name:
            raise ValueError(f"Expected {self.map_name}, got {task.family}")
        metadata = json.loads((task.episode_dir / "metadata.json").read_bytes())
        plan = metadata.get("fleet")
        if (plan is None) != (self.fleet is None):
            raise ValueError(f"Simulator fleet does not match {task.episode_id}")
        if plan is None:
            self._restore_fixed_vehicle(
                task,
                metadata["geometry"]
            )
        else:
            if plan["target"]["actor_name"] != task.target_actor:
                raise ValueError(f"Fleet target does not match {task.episode_id}")
            # Replay the recorded assignment, including paint and all background
            # vehicles. activate() also checks every actor's position and rotation.
            self.fleet.activate(
                plan,
                _checked_batch
            )

        camera = metadata["camera"]
        self.size = (camera["width"], camera["height"])
        self.pitch = camera["pitch_deg"]
        self._vertical_transform = None
        if "vertical_fov_deg" in camera:
            # Match collect_decoupled.py: Unreal renders square pixels, while the
            # recorded RGB and target boxes use the calibrated vertical focal length.
            scale = camera["K"][1][1] / camera["K"][0][0]
            center_y = (self.size[1] - 1) / 2
            self._vertical_transform = np.array([
                [1.0, 0.0, 0.0],
                [0.0, scale, center_y * (1.0 - scale)],
            ])
        self._request(f"vset {self.camera}/size {self.size[0]} {self.size[1]}")
        self._request(f"vset {self.camera}/fov {camera['horizontal_fov_deg']}")
        if self.fleet is not None:
            fov = float(self._request(f"vget {self.camera}/fov"))
            if not abs(fov - camera["horizontal_fov_deg"]) < 0.001:
                raise RuntimeError(f"Camera FOV mismatch for {task.episode_id}: {fov}")
        self._set_pose(task.start_pose)
        # observe() also discards one render. Match the collector's warmup on
        # a cold camera and its two renders after switching the vehicle layout.
        for _ in range(self.warmup_frames - 1):
            self._request(f"vget {self.camera}/lit bmp")
        self.warmup_frames = 2 if self.fleet is not None else 0
        rgb, pose = self.observe()
        error = pose - task.start_pose
        if np.max(np.abs(error[:3])) > 3.0 or abs((error[3] + 180) % 360 - 180) > 1.0:
            raise RuntimeError(f"Camera start pose mismatch for {task.episode_id}: {pose}")
        return rgb, pose

    def _set_pose(
        self,
        pose
    ):
        x, y, z, yaw = pose
        # The TJK UnrealCV build only exposes separate location and rotation commands.
        self._request(f"vset {self.camera}/location {x:.6f} {y:.6f} {z:.6f}")
        self._request(f"vset {self.camera}/rotation {self.pitch:.6f} {yaw:.6f} 0")

    def _pose(self) -> np.ndarray:
        pose = np.asarray(
            self._request(f"vget {self.camera}/location").split() +
            self._request(f"vget {self.camera}/rotation").split(),
            dtype=np.float64
        )
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError(f"Invalid camera pose: {pose}")
        # UnrealCV returns [x_cm, y_cm, z_cm, pitch_deg, yaw_deg, roll_deg].
        if self.fleet is not None and (abs(pose[3] - self.pitch) > 1.0 or abs(pose[5]) > 1.0):
            raise RuntimeError(f"Unexpected Demo3 camera pitch or roll: {pose[3:]}")
        return pose[[0, 1, 2, 4]]

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        before = self._pose()
        # Discard the first render after moving, as in the Gym3600 adapter.
        image_format = "bmp" if self.fleet is not None else "png"
        command = f"vget {self.camera}/lit {image_format}"
        self._request(command)
        with Image.open(BytesIO(self._request(command))) as image:
            if image.size != self.size:
                raise RuntimeError(f"Expected RGB size {self.size}, got {image.size}")
            rgb = np.array(image.convert("RGB"))
        if self._vertical_transform is not None:
            import cv2  # noqa: PLC0415 - only calibrated demo3 captures require OpenCV

            rgb = cv2.warpAffine(
                rgb,
                self._vertical_transform,
                self.size,
                flags=cv2.INTER_LINEAR
            )
        after = self._pose()
        if not np.array_equal(
            before,
            after
        ):
            raise RuntimeError("Camera moved while capturing RGB")
        return rgb, after

    def step(
        self,
        action: np.ndarray
    ) -> np.ndarray:
        target = action_target_pose(
            self._pose(),
            action
        )
        self._set_pose(target)
        return self._pose()
