# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoboLab multi-task Isaac Sim adapter for VLM SFT data collection.

Supports multi-task suite presets (``robolab_core``, ``robolab_pick_place``,
``robolab_stacking``), custom exported task manifests, and individual RoboLab
DROID benchmark tasks (e.g., ``BananaInBowlTask``, ``BananaOnPlateTask``,
``BagelOnPlateTask``, ``BowlInBinTask``, ``BbqSauceInBinTask``,
``CannedFoodInBinTask``).

Provides two execution backends:
1. Direct in-process Isaac Lab / RoboLab ``DroidRelIKActionCfg`` backend
   (default when ``robolab`` is installed in the active Python environment),
   with live privileged-state pick-and-place waypoint planning and Step 2
   recovery re-planning.
2. HDF5 demonstration keyframe extraction (``--demo-dir``) supporting both
   native ``eef_pose``/``gripper_width`` and DROID
   ``observation/robot_state/cartesian_position`` formats.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rlinf.models.embodiment.qwen_vlm.protocol import round_state
from toolkits.sim_sft_data.adapters.base import (
    BaseSimDataAdapter,
    EpisodeContext,
    StepOutcome,
    Waypoint,
)
from toolkits.sim_sft_data.keyframe import (
    KeyframeConfig,
    segment_keyframes,
)
from toolkits.sim_sft_data.perturbation import PerturbationEvent
from toolkits.sim_sft_data.schema import SINGLE_ARM_SCHEMA, EpisodeSpec, SimSpec

ROBOLAB_CAMERAS: tuple[str, ...] = ("over_shoulder_left_camera", "wrist_cam")
ROBOLAB_ENVIRONMENT = """- over_shoulder_left_camera: a fixed over-the-shoulder DROID camera observing the tabletop workspace.
- wrist_cam: a wrist-mounted camera aligned with the Franka end-effector.
- arm and gripper control the end-effector pose in the robot base frame (cm and radians) and finger width (cm).
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet."""

ROBOLAB_SUITES: dict[str, tuple[str, ...]] = {
    "robolab_core": (
        "BananaInBowlTask",
        "BananaOnPlateTask",
        "MarkerInMugTask",
        "WoodSpatulaToBowlTask",
        "BowlInBinTask",
        "CoffeePotInBinTask",
        "BigPumpkinInBinTask",
        "SmallPumpkinInBinTask",
    ),
    "robolab_stacking": (
        "BowlStackingRightOnLeftTask",
        "BlockStackingOrderAgnosticTask",
    ),
    "robolab_pick_place": (
        "BananaInBowlTask",
        "BananaOnPlateTask",
        "MarkerInMugTask",
        "WoodSpatulaToBowlTask",
        "BowlInBinTask",
        "CoffeePotInBinTask",
    ),
}

# Mapping from benchmark task name to (source_object_hint, target_object_hint)
# matched against ``env.unwrapped.scene.rigid_objects`` keys.
_TASK_SRC_DST_HINTS: dict[str, tuple[str, str]] = {
    "BananaInBowlTask": ("banana", "bowl"),
    "BananaOnPlateTask": ("banana", "plate"),
    "MarkerInMugTask": ("marker", "mug"),
    "WoodSpatulaToBowlTask": ("spoon", "bowl"),
    "BowlInBinTask": ("bowl", "bin"),
    "CoffeePotInBinTask": ("coffee", "bin"),
    "BigPumpkinInBinTask": ("pumpkin", "bin"),
    "SmallPumpkinInBinTask": ("pumpkin", "bin"),
    "MustardInRightBinTask": ("mustard", "grey_bin_right"),
    "MustardInLeftBinTask": ("mustard", "grey_bin_left"),
    "ClampInRightBinTask": ("clamp", "right_bin"),
    "RubiksCubeOrBananaTask": ("rubiks_cube", "bowl"),
    "RubiksCubeTask": ("rubiks_cube", "bowl"),
    "RubiksCubeLeftOfBowlTask": ("rubiks_cube", "bowl"),
    "RubiksCubeRightOfBowlTask": ("rubiks_cube", "bowl"),
    "RubiksCubeBehindBowlTask": ("rubiks_cube", "bowl"),
    "RubiksCubeInFrontOfBowlTask": ("rubiks_cube", "bowl"),
    "YogurtInBowlTask": ("yogurt_cup", "bowl"),
    "ThrowAwayAppleTask": ("apple", "plasticpail"),
    "FoodPacking1BoxesTask": ("cheez_it", "bin_a06"),
    "FoodPacking1CansTask": ("tomato_soup_can", "bin_a06"),
    "CannedFoodInBinTask": ("canned_tuna", "grey_bin"),
    "LargerObjectRaisinBoxInBinTask": ("raisin_box", "grey_bin"),
    "SmallerObjectButterInBinTask": ("butter", "grey_bin"),
    "OneBottleInSquarePailTask": ("whitepackerbottle_a01", "squarepail"),
    "SauceBottlesCrateTask": ("bbq_sauce_bottle", "purple_crate"),
    "FoodPackingByColorTask": ("mustard", "bin_a06"),
    "FruitsOnionTask": ("redonion", "wooden_bowl"),
    "FruitsOnionToPlateTask": ("redonion", "clay_plates"),
    "FruitsMovingTask": ("orange_01", "serving_bowl"),
    "FruitsOrangesOnPlateTask": ("orange", "plate"),
    "FruitsGreenLimesOnPlateTask": ("lime", "plate"),
    "BowlStackingRightOnLeftTask": ("right", "left"),
    "BlockStackingOrderAgnosticTask": ("block", "block"),
}


def resolve_robolab_tasks(suite: str, manifest_path: Path | None = None) -> list[str]:
    """Expand a RoboLab suite preset, manifest JSON, or single task name."""
    if manifest_path is not None and manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [
                str(item["name"] if isinstance(item, dict) else item) for item in data
            ]
        if isinstance(data, dict) and "tasks" in data:
            return [
                str(item["name"] if isinstance(item, dict) else item)
                for item in data["tasks"]
            ]
    key = suite.strip()
    if key in ROBOLAB_SUITES:
        return list(ROBOLAB_SUITES[key])
    if key.lower() in ROBOLAB_SUITES:
        return list(ROBOLAB_SUITES[key.lower()])
    return [key]


def _find_robolab_demos(demo_dir: Path | None, task_name: str) -> list[Path]:
    if demo_dir is None or not demo_dir.is_dir():
        return []
    task_dir = demo_dir / task_name
    if task_dir.is_dir():
        return sorted(task_dir.rglob("*.hdf5")) + sorted(task_dir.rglob("*.h5"))
    return [
        p
        for p in sorted(demo_dir.rglob("*.hdf5")) + sorted(demo_dir.rglob("*.h5"))
        if task_name.lower() in p.as_posix().lower()
    ]


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = [float(v) for v in quat]
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


def _make_state(
    x: float,
    y: float,
    z: float,
    rpy: tuple[float, float, float],
    width: float,
) -> dict[str, dict[str, float]]:
    return round_state(
        {
            "arm": {
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "roll": float(rpy[0]),
                "pitch": float(rpy[1]),
                "yaw": float(rpy[2]),
            },
            "gripper": {"width": float(width)},
        }
    )


def _resize_rgb(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.uint8)[..., :3]
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr.copy()
    return np.asarray(
        Image.fromarray(arr).resize((width, height), Image.BILINEAR),
        dtype=np.uint8,
    )


class RoboLabSimDataAdapter(BaseSimDataAdapter):
    """Multi-task RoboLab adapter using Isaac Lab ``DroidRelIKActionCfg``."""

    sim_spec = SimSpec(
        sim_name="robolab",
        action_schema=SINGLE_ARM_SCHEMA,
        cameras=ROBOLAB_CAMERAS,
        environment_description=ROBOLAB_ENVIRONMENT,
        default_camera_height=512,
        default_camera_width=512,
    )

    def __init__(
        self,
        *,
        camera_height: int | None = None,
        camera_width: int | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            camera_height=camera_height,
            camera_width=camera_width,
            extra_config=extra_config,
        )
        self._app: Any = None
        self._env: Any = None
        self._env_cfg: Any = None
        self._active_task: str | None = None
        self._last_obs: dict[str, Any] | None = None
        self._neutral_rpy: tuple[float, float, float] = (3.14, 0.0, 0.0)
        self._gripper_closed: bool = False
        self._remaining_budget: int = int(
            self.extra_config.get("native_step_budget", 400)
        )
        self._max_action_steps: int = int(self.extra_config.get("max_action_steps", 60))

    @classmethod
    def list_episodes(
        cls,
        *,
        suite: str,
        task_ids: list[int] | None = None,
        max_trials_per_task: int = 5,
        demo_dir: Path | None = None,
        seed: int = 0,
    ) -> list[EpisodeSpec]:
        tasks = resolve_robolab_tasks(suite)
        selected = (
            list(range(len(tasks)))
            if task_ids is None
            else [tid for tid in task_ids if 0 <= tid < len(tasks)]
        )
        specs: list[EpisodeSpec] = []
        for task_id in selected:
            task_name = tasks[task_id]
            demos = _find_robolab_demos(demo_dir, task_name)
            if demos:
                for trial_id, path in enumerate(demos[:max_trials_per_task]):
                    specs.append(
                        EpisodeSpec(
                            sim_name="robolab",
                            suite=suite,
                            task_id=task_id,
                            trial_id=trial_id,
                            task_name=task_name,
                            seed=seed + task_id * 1000 + trial_id,
                            demo_path=str(path),
                            demo_key=path.stem,
                        )
                    )
                continue

            for trial_id in range(max_trials_per_task):
                specs.append(
                    EpisodeSpec(
                        sim_name="robolab",
                        suite=suite,
                        task_id=task_id,
                        trial_id=trial_id,
                        task_name=task_name,
                        seed=seed + task_id * 1000 + trial_id,
                    )
                )
        return specs

    def _ensure_app(self) -> None:
        if self._app is not None:
            return
        try:
            import cv2  # noqa: F401 -- RoboLab requires OpenCV before Isaac Lab.
            from isaaclab.app import AppLauncher
        except ImportError as exc:
            raise ModuleNotFoundError(
                "RoboLab / Isaac Lab is not installed in this Python environment. "
                "Install it with `bash requirements/install.sh embodied --model openpi --env robolab`."
            ) from exc

        device = str(self.extra_config.get("device", "cuda:0"))
        self._app = AppLauncher(
            headless=True,
            enable_cameras=True,
            device=device,
        ).app

    def _create_relik_env(self, task_name: str, seed: int) -> None:
        self._ensure_app()
        import robolab.constants
        from robolab.constants import TASK_DIR
        from robolab.core.environments.factory import (
            auto_discover_and_create_cfgs,
            get_envs,
        )
        from robolab.core.environments.runtime import create_env, end_episode
        from robolab.core.observations.observation_utils import (
            generate_image_obs_from_cameras,
            generate_obs_cfg,
        )
        from robolab.registrations.droid.camera_presets import WRIST_LEFT
        from robolab.robots.droid import (
            DroidCfg,
            DroidIKActionCfg,
            ProprioceptionObservationCfg,
            WristCameraCfg,
            contact_gripper,
        )
        from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
        from robolab.variations.lighting import SphereLightCfg

        if self._env is not None:
            try:
                end_episode(self._env)
                self._env.close()
            except Exception:
                pass
            self._env = None

        robolab.constants.VERBOSE = False
        robolab.constants.RECORD_IMAGE_DATA = False
        robolab.constants.set_output_dir(
            str(Path(tempfile.gettempdir()) / f"robolab_out_{os.getpid()}")
        )
        device = str(self.extra_config.get("device", "cuda:0"))
        image_obs_cfg = generate_image_obs_from_cameras(WRIST_LEFT)
        obs_cfg = generate_obs_cfg(
            {
                "image_obs": image_obs_cfg(),
                "proprio_obs": ProprioceptionObservationCfg(),
            }
        )
        scene_cams = [c for c in WRIST_LEFT if c is not WristCameraCfg]
        auto_discover_and_create_cfgs(
            task_dir=TASK_DIR,
            task_subdirs=["benchmark"],
            tasks=task_name,
            pattern="*.py",
            env_prefix="",
            env_postfix="AbsIK",
            observations_cfg=obs_cfg(),
            actions_cfg=DroidIKActionCfg(),
            robot_cfg=DroidCfg,
            camera_cfg=scene_cams,
            lighting_cfg=SphereLightCfg,
            background_cfg=HomeOfficeBackgroundCfg,
            contact_gripper=contact_gripper,
            dt=1 / (60 * 2),
            render_interval=8,
            decimation=8,
            seed=seed,
        )
        matching = get_envs(task=task_name)
        if not matching:
            raise ValueError(f"RoboLab task {task_name!r} was not discovered.")
        self._env, self._env_cfg = create_env(
            matching[0],
            num_envs=1,
            device=device,
            seed=seed,
            use_fabric=True,
        )
        self._active_task = task_name

    def _base_transform(self) -> tuple[np.ndarray, np.ndarray]:
        robot = self._env.unwrapped.scene["robot"]
        pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
        quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
        return pos, _quat_wxyz_to_matrix(quat)

    def _world_to_base_cm(self, world_pos: np.ndarray) -> np.ndarray:
        base_pos, base_rot = self._base_transform()
        return base_rot.T @ (np.asarray(world_pos, dtype=np.float64) - base_pos) * 100.0

    def _measure_state(self, obs: dict[str, Any]) -> dict[str, dict[str, float]]:
        proprio = obs["proprio_obs"]
        # DroidIKActionCfg tracks base_link position (ee_pos); read orientation from
        # eef_quat (rotated away from base_link's pitch=+pi/2 Euler gimbal lock).
        ee_pos = (
            proprio.get("ee_pos", proprio["eef_pos"])[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        ee_quat = (
            proprio.get("eef_quat", proprio["ee_quat"])[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        grip = float(proprio["gripper_pos"][0].detach().cpu().numpy().reshape(-1)[0])
        # DROID gripper_pos is 0.0 when open and ~0.8/1.0 when closed.
        width_cm = float(np.clip(1.0 - grip, 0.0, 1.0) * 8.0)
        roll, pitch, yaw = _quat_wxyz_to_rpy(ee_quat)
        return _make_state(
            ee_pos[0] * 100.0,
            ee_pos[1] * 100.0,
            ee_pos[2] * 100.0,
            (roll, pitch, yaw),
            width_cm,
        )

    def _extract_images(self, obs: dict[str, Any]) -> list[np.ndarray]:
        img_obs = obs["image_obs"]
        return [
            _resize_rgb(
                img_obs[cam][0].detach().cpu().numpy(),
                self.camera_height,
                self.camera_width,
            )
            for cam in self.sim_spec.cameras
        ]

    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        task_name = spec.task_name or spec.suite
        if self._env is None or self._active_task != task_name:
            self._create_relik_env(task_name, spec.seed)
        elif hasattr(self._env.unwrapped, "reset_eval_state"):
            # RobolabEnv freezes terminated envs until reset_eval_state() clears them.
            self._env.unwrapped.reset_eval_state()
        obs, _info = self._env.reset(seed=spec.seed)
        self._last_obs = obs
        self._gripper_closed = False
        self._remaining_budget = int(self.extra_config.get("native_step_budget", 400))
        init_state = self._measure_state(obs)
        arm = init_state["arm"]
        self._neutral_rpy = (arm["roll"], arm["pitch"], arm["yaw"])
        self._neutral_quat = (
            obs["proprio_obs"]
            .get("ee_quat", obs["proprio_obs"]["eef_quat"])[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        raw_instr = getattr(self._env_cfg, "instruction", None)
        if isinstance(raw_instr, dict):
            instruction = str(
                raw_instr.get("default")
                or next(iter(raw_instr.values()), f"Complete {task_name}.")
            )
        elif raw_instr:
            instruction = str(raw_instr)
        else:
            instruction = f"Complete the RoboLab task {task_name}."

        return EpisodeContext(
            spec=spec,
            instruction=instruction,
            source_type="hdf5_demo" if spec.demo_path else "privileged_planner",
            initial_state=init_state,
            initial_images=self._extract_images(obs),
            extra={"task_name": task_name},
        )

    def _resolve_src_dst_objects(self, task_name: str) -> tuple[np.ndarray, np.ndarray]:
        rigid_objs = self._env.unwrapped.scene.rigid_objects
        names = [k for k in rigid_objs.keys() if "table" not in k.lower()]
        src_hint, dst_hint = _TASK_SRC_DST_HINTS.get(task_name, ("", ""))

        def _pick(hint: str, exclude: str | None = None) -> str | None:
            for k in names:
                if k == exclude:
                    continue
                if hint and hint.lower() in k.lower():
                    return k
            for k in names:
                if k != exclude:
                    return k
            return None

        src_key = _pick(src_hint)
        dst_key = _pick(dst_hint, exclude=src_key)
        if src_key is None or dst_key is None:
            raise RuntimeError(
                f"RoboLab planner could not resolve src/dst objects from {names}"
            )
        src_w = rigid_objs[src_key].data.root_pos_w[0].detach().cpu().numpy()
        dst_w = rigid_objs[dst_key].data.root_pos_w[0].detach().cpu().numpy()
        return self._world_to_base_cm(src_w), self._world_to_base_cm(dst_w)

    def _plan_pick_place_waypoints(
        self, task_name: str, *, already_grasped: bool = False
    ) -> list[Waypoint]:
        src, dst = self._resolve_src_dst_objects(task_name)
        sx, sy, sz = [float(v) for v in src]
        dx, dy, dz = [float(v) for v in dst]
        rpy = self._neutral_rpy
        # In RoboLab's DROID USD, Robotiq 2F-85 base_link is offset from the
        # symmetric fingertip pinch center (verified visually on wrist_cam), and
        # the fingertip tips extend 16.28 cm below base_link. Keep z_grasp above
        # table_z + 16.4 cm so fingertips never collide with the tabletop.
        flange_x = 1.2
        flange_y = 2.8
        flange_z = 13.2
        table_z = 0.0
        rigid_objs = self._env.unwrapped.scene.rigid_objects
        for k, v in rigid_objs.items():
            if "table" in k.lower():
                tz_cm = float(
                    self._world_to_base_cm(v.data.root_pos_w[0].detach().cpu().numpy())[
                        2
                    ]
                )
                table_z = tz_cm
                break
        gx, gy = sx + flange_x, sy + flange_y
        spatial_offsets = {
            "RubiksCubeLeftOfBowlTask": (0.0, 16.5),
            "RubiksCubeRightOfBowlTask": (0.0, -16.5),
            "RubiksCubeBehindBowlTask": (16.5, 0.0),
            "RubiksCubeInFrontOfBowlTask": (-16.5, 0.0),
        }
        ox_cm, oy_cm = spatial_offsets.get(task_name, (0.0, 0.0))
        is_spatial_table_place = task_name in spatial_offsets
        px, py = dx + ox_cm + flange_x, dy + oy_cm + flange_y
        is_tall_container = any(
            tok in task_name.lower() for tok in ("bin", "pail", "crate", "box", "mug")
        )
        z_grasp = max(table_z + 16.4, sz + flange_z)
        z_approach = z_grasp + 14.0
        z_lift = max(z_grasp, dz + flange_z) + (24.0 if is_tall_container else 18.0)
        if is_spatial_table_place:
            z_place = max(table_z + 17.5, sz + flange_z + 2.5)
        else:
            z_place = dz + (27.0 if is_tall_container else 21.0)

        waypoints: list[Waypoint] = []
        if not already_grasped:
            waypoints.extend(
                [
                    Waypoint(_make_state(gx, gy, z_approach, rpy, 8.0), "approach_obj"),
                    Waypoint(_make_state(gx, gy, z_grasp, rpy, 8.0), "pre_grasp"),
                    Waypoint(
                        _make_state(gx, gy, z_grasp, rpy, 0.0),
                        "grasp",
                        explicit_gripper_delta={"gripper": -8.0},
                    ),
                    Waypoint(_make_state(gx, gy, z_lift, rpy, 0.0), "lift"),
                ]
            )
        waypoints.extend(
            [
                Waypoint(_make_state(px, py, z_lift, rpy, 0.0), "transit"),
                Waypoint(_make_state(px, py, z_place, rpy, 0.0), "pre_place"),
                Waypoint(
                    _make_state(px, py, z_place, rpy, 8.0),
                    "release",
                    explicit_gripper_delta={"gripper": 8.0},
                ),
                Waypoint(_make_state(px, py, z_lift + 4.0, rpy, 8.0), "retreat"),
            ]
        )
        return waypoints

    def plan_waypoints(
        self,
        ctx: EpisodeContext,
        keyframe_cfg: KeyframeConfig,
    ) -> list[Waypoint]:
        if ctx.spec.demo_path:
            import h5py

            with h5py.File(ctx.spec.demo_path, "r") as hf:
                if "eef_pose" in hf:
                    poses = np.asarray(hf["eef_pose"], dtype=np.float64)
                    widths = np.asarray(hf["gripper_width"], dtype=np.float64)
                    width_scale = 100.0 if float(np.max(widths)) <= 0.15 else 1.0
                elif "observation" in hf and "robot_state" in hf["observation"]:
                    rs = hf["observation"]["robot_state"]
                    poses = np.asarray(rs["cartesian_position"], dtype=np.float64)
                    widths = np.asarray(rs["gripper_position"], dtype=np.float64)
                    width_scale = 8.0
                else:
                    raise KeyError(
                        f"Unsupported RoboLab HDF5 layout in {ctx.spec.demo_path}; "
                        "expected 'eef_pose'/'gripper_width' or DROID "
                        "'observation/robot_state/cartesian_position'."
                    )

            dense_states = [
                _make_state(
                    poses[t, 0] * 100.0,
                    poses[t, 1] * 100.0,
                    poses[t, 2] * 100.0,
                    (poses[t, 3], poses[t, 4], poses[t, 5]),
                    float(widths[t]) * width_scale,
                )
                for t in range(len(poses))
            ]
            kf_indices = segment_keyframes(
                dense_states, SINGLE_ARM_SCHEMA, keyframe_cfg
            )
            return [
                Waypoint(target_state=dense_states[i], phase_tag="hdf5_move")
                for i in kf_indices
            ]

        return self._plan_pick_place_waypoints(self._active_task or ctx.spec.task_name)

    def plan_recovery_waypoints(
        self,
        ctx: EpisodeContext,
        current_state: dict[str, dict[str, float]],
        remaining_waypoints: list[Waypoint],
        event: PerturbationEvent,
    ) -> list[Waypoint]:
        if ctx.source_type == "privileged_planner" and self._env is not None:
            recovered: list[Waypoint] = []
            if event.mode == "premature_close" or (
                event.phase_tag in ("approach_obj", "pre_grasp", "grasp")
                and current_state["gripper"]["width"] < 5.0
            ):
                open_st = copy.deepcopy(current_state)
                open_st["gripper"]["width"] = 8.0
                recovered.append(
                    Waypoint(
                        target_state=open_st,
                        phase_tag="recovery_open",
                        explicit_gripper_delta={"gripper": 8.0},
                    )
                )
            already_grasped = (
                event.phase_tag not in ("approach_obj", "pre_grasp", "grasp")
                and current_state["gripper"]["width"] < 6.5
            )
            fresh = self._plan_pick_place_waypoints(
                self._active_task or ctx.spec.task_name,
                already_grasped=already_grasped,
            )
            if fresh:
                fresh[0].phase_tag = "recovery_realign"
            recovered.extend(fresh)
            return recovered
        return super().plan_recovery_waypoints(
            ctx, current_state, remaining_waypoints, event
        )

    def execute_macro_action(
        self,
        action: dict[str, dict[str, float]],
    ) -> StepOutcome:
        import torch

        if self._env is None or self._last_obs is None:
            raise RuntimeError("RoboLab episode must be opened before stepping.")

        start_state = self._measure_state(self._last_obs)
        target = {
            k: start_state["arm"][k] + float(action["arm"][k])
            for k in SINGLE_ARM_SCHEMA["arm"]
        }
        grip_delta = float(action["gripper"]["width"])
        # BinaryJointPositionZeroToOneAction: >0.5 closes, <=0.5 opens.
        # Latch commanded gripper state so holding a thick object (where finger_joint
        # stops partway closed) never accidentally triggers an open command.
        if grip_delta > 0.5:
            self._gripper_closed = False
        elif grip_delta < -0.5:
            self._gripper_closed = True
        grip_cmd = 1.0 if self._gripper_closed else 0.0
        grip_changing = abs(grip_delta) > 0.5

        steps = min(self._max_action_steps, max(self._remaining_budget, 0))
        obs = self._last_obs
        taken = 0
        done = False
        success = False
        outcome = "timeout"
        best_err = float("inf")
        stall = 0
        # DroidIKActionCfg takes 8D [tx, ty, tz, qw, qx, qy, qz, grip_cmd] in robot-root frame.
        target_pos_m = np.array(
            [target["x"] / 100.0, target["y"] / 100.0, target["z"] / 100.0],
            dtype=np.float64,
        )
        rot_active = any(
            abs(float(action["arm"][k])) > 0.08 for k in ("roll", "pitch", "yaw")
        )
        base_quat = getattr(
            self,
            "_neutral_quat",
            np.array([0.70710678, 0.0, 0.70710678, 0.0], dtype=np.float64),
        )
        if rot_active:
            dr, dp_a, dy = (
                float(action["arm"]["roll"]),
                float(action["arm"]["pitch"]),
                float(action["arm"]["yaw"]),
            )
            cr, sr = np.cos(dr * 0.5), np.sin(dr * 0.5)
            cp, sp = np.cos(dp_a * 0.5), np.sin(dp_a * 0.5)
            cy, sy = np.cos(dy * 0.5), np.sin(dy * 0.5)
            dq = np.array(
                [
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                ],
                dtype=np.float64,
            )
            w1, x1, y1, z1 = dq
            w2, x2, y2, z2 = base_quat
            target_quat = np.array(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ],
                dtype=np.float64,
            )
            target_quat /= max(float(np.linalg.norm(target_quat)), 1e-8)
        else:
            target_quat = base_quat

        act_tensor = torch.zeros((1, 8), device=self._env.device, dtype=torch.float32)
        act_tensor[0, 3:7] = torch.as_tensor(target_quat, device=self._env.device)
        act_tensor[0, 7] = grip_cmd
        max_step_m = 0.018

        for _ in range(steps):
            curr = self._measure_state(obs)["arm"]
            curr_pos_m = np.array(
                [curr["x"] / 100.0, curr["y"] / 100.0, curr["z"] / 100.0],
                dtype=np.float64,
            )
            pos_err_m = target_pos_m - curr_pos_m
            err_norm = float(np.linalg.norm(pos_err_m))
            arm_reached = err_norm < 0.008
            # Robotiq 2F-85 needs ~22 steps to fully close/open.
            grip_done = (not grip_changing) or taken >= 22
            if arm_reached and grip_done and taken > 0:
                outcome = "reached"
                break
            if err_norm < best_err - 0.0015:
                best_err = err_norm
                stall = 0
            else:
                stall += 1
                if stall >= 15 and grip_done:
                    outcome = "stopped"
                    break

            # Smooth Cartesian velocity ramp avoids flinging grasped objects during lift/transit.
            if err_norm > max_step_m:
                cmd_pos_m = curr_pos_m + pos_err_m * (max_step_m / err_norm)
            else:
                cmd_pos_m = target_pos_m
            act_tensor[0, :3] = torch.as_tensor(cmd_pos_m, device=self._env.device)
            obs, _rew, term, trunc, _info = self._env.step(act_tensor)
            taken += 1
            term_flag = bool(term[0].item()) if hasattr(term, "item") else bool(term)
            trunc_flag = (
                bool(trunc[0].item()) if hasattr(trunc, "item") else bool(trunc)
            )
            if term_flag or trunc_flag:
                tm = getattr(self._env.unwrapped, "termination_manager", None)
                if tm is not None and "success" in tm.active_terms:
                    success = bool(tm.get_term("success")[0].item())
                else:
                    success = term_flag and not trunc_flag
                done = True
                outcome = "done"
                break

        self._last_obs = obs
        self._remaining_budget = max(self._remaining_budget - taken, 0)
        if self._remaining_budget <= 0 and not done:
            done = True
            outcome = "budget"
        return StepOutcome(
            state=self._measure_state(obs),
            images=[] if done else self._extract_images(obs),
            reward=1.0 if success else 0.0,
            done=done,
            success=success,
            outcome=outcome,
            native_steps=taken,
        )

    def close(self) -> None:
        env = self._env
        self._env = None
        self._last_obs = None
        self._active_task = None
        if env is not None:
            try:
                from robolab.core.environments.runtime import end_episode

                end_episode(env)
            except Exception:
                pass
            try:
                env.close()
            except Exception:
                pass
        app = self._app
        self._app = None
        if app is not None:
            try:
                app.close()
            except Exception:
                pass
