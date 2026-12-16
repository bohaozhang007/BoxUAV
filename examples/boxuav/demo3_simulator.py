"""Demo3 rollouts on a local or preloaded UnrealCV map."""

from contextlib import contextmanager
from io import BytesIO
import json
import sys

import numpy as np
from openpi_client.boxuav_geometry import action_target_pose
from PIL import Image

from .gym3600_tasks import GymTask


@contextmanager
def local_demo3_simulator(
    map_name: str,
    port: int
):
    from acquisition.bootstrap import ROOT

    # The standalone collector imports its sibling modules by name.
    app = str(ROOT / "TJK_Standalone_Linux/app")
    if app not in sys.path:
        sys.path.insert(
            0,
            app
        )
    from fixed_fleet import FixedFleet
    from modular_fleet import ModularFleet
    from simulator import Simulator

    fleet = {"DowntownWest": FixedFleet, "ModularNeighborhood": ModularFleet}[map_name]
    print(
        f"Loading {map_name} and its fixed fleet on UnrealCV port {port}",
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
        yield Demo3Simulator(
            sim.api.client,
            map_name,
            camera_id=sim.camera,
            warmup_frames=100 if map_name == "DowntownWest" else 0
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
        warmup_frames: int = 0
    ):
        self.client = client
        self.map_name = map_name
        self.camera = f"/camera/{camera_id}"
        self.warmup_frames = warmup_frames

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

    def reset_task(
        self,
        task: GymTask
    ) -> tuple[np.ndarray, np.ndarray]:
        if task.family != self.map_name:
            raise ValueError(f"Expected {self.map_name}, got {task.family}")
        metadata = json.loads((task.episode_dir / "metadata.json").read_bytes())
        geometry = metadata["geometry"]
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
        self._set_pose(task.start_pose)
        # DowntownWest exposure settles over rendered frames on a cold camera.
        for _ in range(self.warmup_frames):
            self._request(f"vget {self.camera}/lit bmp")
        self.warmup_frames = 0
        return self.observe()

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
        return pose[[0, 1, 2, 4]]

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        before = self._pose()
        # Discard the first render after moving, as in the Gym3600 adapter.
        command = f"vget {self.camera}/lit png"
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
