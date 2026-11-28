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

"""ManiSkill3 multi-task simulator adapter for VLM SFT data collection.

Supports multi-task suite presets (``maniskill_core``, ``maniskill_tabletop``,
``maniskill_rlinf``) as well as any individual ManiSkill3 gymnasium env ID
(e.g., ``PickCube-v1``, ``StackCube-v1``, ``PushCube-v1``, ``PullCube-v1``,
``PlaceSphere-v1``, ``LiftPegUpright-v1``, ``PutCarrotOnPlateInScene-v1``,
``PutOnPlateInScene25Main-v3``).

Provides two expert waypoint sources:
1. ManiSkill3 HDF5 demonstration files (``*.h5`` / ``*.hdf5``) when
   ``demo_dir`` is supplied.
2. Live privileged-state geometric planning over SAPIEN actor poses in the
   robot base frame, plus dynamic recovery re-planning after Step 2
   perturbations.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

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
    wrap_angle_rad,
)
from toolkits.sim_sft_data.perturbation import PerturbationEvent
from toolkits.sim_sft_data.schema import SINGLE_ARM_SCHEMA, EpisodeSpec, SimSpec

MANISKILL_CAMERAS: tuple[str, ...] = ("base_camera", "hand_camera")
MANISKILL_ENVIRONMENT = """- base_camera: a fixed third-person camera observing the tabletop and robot arm.
- hand_camera: a wrist-mounted camera moving with the gripper.
- arm and gripper control the single robot arm in the robot base frame (cm and radians).
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet."""

MANISKILL_SUITES: dict[str, tuple[str, ...]] = {
    "maniskill_core": (
        "PickCube-v1",
        "StackCube-v1",
        "PushCube-v1",
        "PullCube-v1",
        "PlaceSphere-v1",
        "LiftPegUpright-v1",
    ),
    "maniskill_rlinf": (
        "PutCarrotOnPlateInScene-v1",
        "PutOnPlateInScene25Main-v3",
    ),
    "maniskill_tabletop": (
        "PickCube-v1",
        "StackCube-v1",
        "PushCube-v1",
        "PullCube-v1",
        "PlaceSphere-v1",
        "LiftPegUpright-v1",
        "PutCarrotOnPlateInScene-v1",
        "PutOnPlateInScene25Main-v3",
    ),
}

MANISKILL_DEFAULT_INSTRUCTIONS: dict[str, str] = {
    "PickCube-v1": "pick up the red cube and move it to the green target position",
    "StackCube-v1": "pick up the red cube and stack it on top of the green cube",
    "PushCube-v1": "push the cube onto the red and white circular target region",
    "PullCube-v1": "pull the cube onto the red and white circular target region",
    "PlaceSphere-v1": "pick up the blue sphere and place it into the green bin",
    "LiftPegUpright-v1": "pick up the peg and lift it upright on the table",
    "PutCarrotOnPlateInScene-v1": "put the carrot on the plate",
    "PutOnPlateInScene25Main-v3": "put the target object on the plate",
}


def resolve_maniskill_tasks(suite: str) -> list[str]:
    """Expand a ManiSkill suite preset or single env ID into ordered task IDs."""
    key = suite.strip()
    if key in MANISKILL_SUITES:
        return list(MANISKILL_SUITES[key])
    if key.lower() in MANISKILL_SUITES:
        return list(MANISKILL_SUITES[key.lower()])
    return [key]


def _to_numpy(value: Any, dtype: Any = np.float64) -> np.ndarray:
    """Convert a NumPy array, scalar, or GPU/CPU PyTorch tensor to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _quat_wxyz_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    """Convert SAPIEN (w, x, y, z) quaternion to fixed-axis (roll, pitch, yaw)."""
    w, x, y, z = [float(v) for v in quat]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in quat]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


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


def _find_maniskill_demo_file(demo_dir: Path | None, env_id: str) -> Path | None:
    if demo_dir is None or not demo_dir.is_dir():
        return None
    for ext in ("*.h5", "*.hdf5"):
        for candidate in sorted(demo_dir.rglob(ext)):
            if env_id.lower() in candidate.as_posix().lower():
                return candidate
    # Fallback: single demo file in demo_dir when collecting one env ID.
    all_files = sorted(demo_dir.rglob("*.h5")) + sorted(demo_dir.rglob("*.hdf5"))
    return all_files[0] if len(all_files) == 1 else None


class ManiSkillSimDataAdapter(BaseSimDataAdapter):
    """Multi-task ManiSkill3 adapter with PD macro-control & live recovery."""

    sim_spec = SimSpec(
        sim_name="maniskill",
        action_schema=SINGLE_ARM_SCHEMA,
        cameras=MANISKILL_CAMERAS,
        environment_description=MANISKILL_ENVIRONMENT,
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
        self._env: Any = None
        self._env_id: str = ""
        self._neutral_rpy: tuple[float, float, float] = (3.14, 0.0, 0.0)
        self._remaining_budget: int = int(
            self.extra_config.get("native_step_budget", 250)
        )
        self._max_action_steps: int = int(self.extra_config.get("max_action_steps", 80))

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
        tasks = resolve_maniskill_tasks(suite)
        selected = (
            list(range(len(tasks)))
            if task_ids is None
            else [tid for tid in task_ids if 0 <= tid < len(tasks)]
        )
        specs: list[EpisodeSpec] = []
        for task_id in selected:
            env_id = tasks[task_id]
            demo_file = _find_maniskill_demo_file(demo_dir, env_id)
            if demo_file is not None:
                import h5py

                with h5py.File(demo_file, "r") as hf:
                    traj_keys = sorted(
                        [k for k in hf.keys() if k.startswith("traj_")],
                        key=lambda k: int(k.split("_")[-1])
                        if k.split("_")[-1].isdigit()
                        else k,
                    )
                for trial_id, key in enumerate(traj_keys[:max_trials_per_task]):
                    specs.append(
                        EpisodeSpec(
                            sim_name="maniskill",
                            suite=suite,
                            task_id=task_id,
                            trial_id=trial_id,
                            task_name=env_id,
                            seed=seed + task_id * 1000 + trial_id,
                            demo_path=str(demo_file),
                            demo_key=key,
                            extra={"env_id": env_id},
                        )
                    )
                continue

            for trial_id in range(max_trials_per_task):
                specs.append(
                    EpisodeSpec(
                        sim_name="maniskill",
                        suite=suite,
                        task_id=task_id,
                        trial_id=trial_id,
                        task_name=env_id,
                        seed=seed + task_id * 1000 + trial_id,
                        extra={"env_id": env_id},
                    )
                )
        return specs

    def _base_transform(self) -> tuple[np.ndarray, np.ndarray]:
        pose = self._env.unwrapped.agent.robot.pose
        pos = _to_numpy(pose.p, np.float64).reshape(-1)[:3]
        quat = _to_numpy(pose.q, np.float64).reshape(-1)[:4]
        return pos, _quat_wxyz_to_matrix(quat)

    def _world_to_base_cm(self, world_pos: np.ndarray) -> np.ndarray:
        base_pos, base_rot = self._base_transform()
        return (
            base_rot.T
            @ (_to_numpy(world_pos, np.float64).reshape(3) - base_pos)
            * 100.0
        )

    def _measure_state(self) -> dict[str, dict[str, float]]:
        unwrapped = self._env.unwrapped
        tcp_pose = unwrapped.agent.tcp.pose
        tcp_world_p = _to_numpy(tcp_pose.p, np.float64).reshape(-1)[:3]
        tcp_world_q = _to_numpy(tcp_pose.q, np.float64).reshape(-1)[:4]
        base_pos, base_rot = self._base_transform()
        pos_cm = base_rot.T @ (tcp_world_p - base_pos) * 100.0
        tcp_rot_base = base_rot.T @ _quat_wxyz_to_matrix(tcp_world_q)
        # Extract fixed-axis RPY matching LIBERO convention.
        sp = min(1.0, max(-1.0, -float(tcp_rot_base[2, 0])))
        if abs(sp) < 1.0 - 1e-9:
            roll = float(np.arctan2(tcp_rot_base[2, 1], tcp_rot_base[2, 2]))
            pitch = float(np.arcsin(sp))
            yaw = float(np.arctan2(tcp_rot_base[1, 0], tcp_rot_base[0, 0]))
        else:
            roll = 0.0
            pitch = float(np.arcsin(sp))
            yaw = float(np.arctan2(-tcp_rot_base[0, 1], tcp_rot_base[1, 1]))

        qpos = _to_numpy(unwrapped.agent.robot.get_qpos(), np.float64).reshape(-1)
        width_cm = float(np.sum(qpos[-2:]) * 100.0) if qpos.size >= 2 else 8.0
        return round_state(
            {
                "arm": {
                    "x": pos_cm[0],
                    "y": pos_cm[1],
                    "z": pos_cm[2],
                    "roll": roll,
                    "pitch": pitch,
                    "yaw": yaw,
                },
                "gripper": {"width": width_cm},
            }
        )

    def _extract_images(self, obs: dict[str, Any]) -> list[np.ndarray]:
        sensor_data = obs.get("sensor_data", {})
        available = list(sensor_data.keys())
        images: list[np.ndarray] = []
        for idx, cam in enumerate(self.sim_spec.cameras):
            chosen = (
                cam
                if cam in sensor_data
                else (available[idx] if idx < len(available) else None)
            )
            if chosen is not None and "rgb" in sensor_data[chosen]:
                arr = _to_numpy(sensor_data[chosen]["rgb"], np.uint8)
                if arr.ndim == 4:
                    arr = arr[0]
                images.append(arr[..., :3].copy())
            else:
                images.append(
                    np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
                )
        return images

    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        try:
            import gymnasium as gym
            import mani_skill.envs  # noqa: F401
        except ImportError as exc:
            raise ModuleNotFoundError(
                "ManiSkill3 is not installed in this Python environment. "
                "Install it with `bash requirements/install.sh embodied --env maniskill`."
            ) from exc

        # Register RLinf's custom ManiSkill scene tasks when available.
        try:
            import rlinf.envs.sim.maniskill.tasks.put_carrot_on_plate  # noqa: F401
            import rlinf.envs.sim.maniskill.tasks.put_on_in_scene_multi  # noqa: F401
        except Exception:
            pass

        self.close()
        env_id = str(spec.extra.get("env_id") or spec.task_name or spec.suite)
        self._env_id = env_id
        sim_backend = str(self.extra_config.get("sim_backend", "cpu"))
        self._remaining_budget = int(self.extra_config.get("native_step_budget", 250))
        self._env = gym.make(
            env_id,
            num_envs=1,
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pose",
            render_mode="rgb_array",
            sim_backend=sim_backend,
            max_episode_steps=self._remaining_budget,
            sensor_configs={
                "width": self.camera_width,
                "height": self.camera_height,
            },
        )
        obs, _info = self._env.reset(seed=spec.seed)
        init_state = self._measure_state()
        arm = init_state["arm"]
        self._neutral_rpy = (arm["roll"], arm["pitch"], arm["yaw"])

        if hasattr(self._env.unwrapped, "get_language_instruction"):
            raw_inst = self._env.unwrapped.get_language_instruction()
            instruction = (
                str(raw_inst[0])
                if isinstance(raw_inst, (list, tuple))
                else str(raw_inst)
            )
        else:
            instruction = MANISKILL_DEFAULT_INSTRUCTIONS.get(
                env_id, f"Complete the ManiSkill task {env_id}."
            )

        return EpisodeContext(
            spec=spec,
            instruction=instruction,
            source_type="hdf5_demo" if spec.demo_path else "privileged_planner",
            initial_state=init_state,
            initial_images=self._extract_images(obs),
            extra={"env_id": env_id},
        )

    def _actor_pos_base_cm(self, *attr_names: str) -> np.ndarray | None:
        unwrapped = self._env.unwrapped
        for name in attr_names:
            obj = getattr(unwrapped, name, None)
            if obj is None:
                continue
            pose = getattr(obj, "pose", None)
            if pose is not None and hasattr(pose, "p"):
                return self._world_to_base_cm(
                    _to_numpy(pose.p, np.float64).reshape(-1)[:3]
                )
            if isinstance(obj, np.ndarray) or hasattr(obj, "cpu"):
                return self._world_to_base_cm(
                    _to_numpy(obj, np.float64).reshape(-1)[:3]
                )
        return None

    def _plan_privileged_waypoints(
        self,
        env_id: str,
        *,
        already_grasped: bool = False,
    ) -> list[Waypoint]:
        rpy = self._neutral_rpy

        if env_id in ("PushCube-v1", "PullCube-v1"):
            cube = self._actor_pos_base_cm("obj", "cube")
            goal = self._actor_pos_base_cm("goal_region", "goal_site")
            if cube is None or goal is None:
                raise RuntimeError(f"Cannot locate cube/goal actors for {env_id}")
            direction = goal[:2] - cube[:2]
            dist = float(np.linalg.norm(direction))
            unit = direction / max(dist, 1e-3)
            behind = cube[:2] - unit * 6.0
            push_end = goal[:2] - unit * 1.0
            z_push = float(cube[2]) + 0.5
            z_high = z_push + 12.0
            return [
                Waypoint(
                    _make_state(behind[0], behind[1], z_high, rpy, 0.0),
                    "approach_obj",
                    explicit_gripper_delta={"gripper": -8.0},
                ),
                Waypoint(
                    _make_state(behind[0], behind[1], z_push, rpy, 0.0), "pre_grasp"
                ),
                Waypoint(
                    _make_state(push_end[0], push_end[1], z_push, rpy, 0.0), "pre_place"
                ),
                Waypoint(
                    _make_state(push_end[0], push_end[1], z_high, rpy, 8.0),
                    "retreat",
                    explicit_gripper_delta={"gripper": 8.0},
                ),
            ]

        if env_id == "LiftPegUpright-v1":
            peg = self._actor_pos_base_cm("peg", "obj")
            if peg is None:
                raise RuntimeError(f"Cannot locate peg actor for {env_id}")
            gx, gy, gz = float(peg[0]), float(peg[1]), float(peg[2])
            return [
                Waypoint(_make_state(gx, gy, gz + 12.0, rpy, 8.0), "approach_obj"),
                Waypoint(_make_state(gx, gy, gz + 0.5, rpy, 8.0), "pre_grasp"),
                Waypoint(
                    _make_state(gx, gy, gz + 0.5, rpy, 0.0),
                    "grasp",
                    explicit_gripper_delta={"gripper": -8.0},
                ),
                Waypoint(_make_state(gx, gy, gz + 16.0, rpy, 0.0), "lift"),
            ]

        # Standard pick-and-place / stacking family:
        # PickCube-v1, StackCube-v1, PlaceSphere-v1, PutCarrotOnPlate*, PutOnPlate*
        src = self._actor_pos_base_cm("cubeA", "obj", "cube", "source_obj")
        dst = self._actor_pos_base_cm(
            "cubeB", "goal_site", "bin", "plate", "target_obj", "goal_pos"
        )
        if src is None or dst is None:
            raise RuntimeError(
                f"Cannot locate source/target actors for ManiSkill task {env_id!r}."
            )

        sx, sy, sz = [float(v) for v in src]
        dx, dy, dz = [float(v) for v in dst]
        z_lift = max(sz, dz) + 12.0
        keep_held = env_id == "PickCube-v1"
        if keep_held:
            z_place = dz
        elif "Stack" in env_id or "Plate" in env_id:
            z_place = dz + 4.2
        else:
            z_place = dz + 4.0

        waypoints: list[Waypoint] = []
        if not already_grasped:
            waypoints.extend(
                [
                    Waypoint(_make_state(sx, sy, sz + 10.0, rpy, 8.0), "approach_obj"),
                    Waypoint(_make_state(sx, sy, sz, rpy, 8.0), "pre_grasp"),
                    Waypoint(
                        _make_state(sx, sy, sz, rpy, 0.0),
                        "grasp",
                        explicit_gripper_delta={"gripper": -8.0},
                    ),
                    Waypoint(_make_state(sx, sy, z_lift, rpy, 0.0), "lift"),
                ]
            )
        waypoints.append(Waypoint(_make_state(dx, dy, z_lift, rpy, 0.0), "transit"))
        waypoints.append(Waypoint(_make_state(dx, dy, z_place, rpy, 0.0), "pre_place"))
        if keep_held:
            waypoints.append(
                Waypoint(_make_state(dx, dy, z_place, rpy, 0.0), "hold_goal")
            )
        else:
            waypoints.append(
                Waypoint(
                    _make_state(dx, dy, z_place, rpy, 8.0),
                    "release",
                    explicit_gripper_delta={"gripper": 8.0},
                )
            )
            waypoints.append(Waypoint(_make_state(dx, dy, z_lift, rpy, 8.0), "retreat"))
        return waypoints

    def plan_waypoints(
        self,
        ctx: EpisodeContext,
        keyframe_cfg: KeyframeConfig,
    ) -> list[Waypoint]:
        if ctx.spec.demo_path and ctx.spec.demo_key:
            import h5py

            with h5py.File(ctx.spec.demo_path, "r") as hf:
                traj = hf[ctx.spec.demo_key]
                tcp = np.asarray(traj["obs"]["extra"]["tcp_pose"], dtype=np.float64)
                qpos = np.asarray(traj["obs"]["agent"]["qpos"], dtype=np.float64)

            dense_states: list[dict[str, dict[str, float]]] = []
            for t in range(len(tcp)):
                pos_cm = tcp[t, :3] * 100.0
                roll, pitch, yaw = _quat_wxyz_to_rpy(tcp[t, 3:7])
                width_cm = (
                    float(np.sum(qpos[t, -2:]) * 100.0) if qpos.shape[1] >= 2 else 8.0
                )
                dense_states.append(
                    _make_state(
                        pos_cm[0], pos_cm[1], pos_cm[2], (roll, pitch, yaw), width_cm
                    )
                )
            kf_indices = segment_keyframes(
                dense_states, SINGLE_ARM_SCHEMA, keyframe_cfg
            )
            return [
                Waypoint(target_state=dense_states[i], phase_tag="hdf5_move")
                for i in kf_indices
            ]

        return self._plan_privileged_waypoints(self._env_id)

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
            fresh = self._plan_privileged_waypoints(
                self._env_id, already_grasped=already_grasped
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
        start_state = self._measure_state()
        target = {
            k: start_state["arm"][k] + float(action["arm"][k])
            for k in SINGLE_ARM_SCHEMA["arm"]
        }
        grip_delta = float(action["gripper"]["width"])
        if grip_delta > 0.5:
            grip_cmd = 1.0
        elif grip_delta < -0.5:
            grip_cmd = -1.0
        else:
            # Hold current gripper state (ManiSkill Panda gripper expects +1 open / -1 close).
            grip_cmd = 1.0 if start_state["gripper"]["width"] >= 4.5 else -1.0
        grip_changing = abs(grip_delta) > 0.5

        steps = min(self._max_action_steps, max(self._remaining_budget, 0))
        obs: dict[str, Any] = {}
        reward = 0.0
        done = False
        success = False
        outcome = "timeout"
        taken = 0
        best_err = float("inf")
        stall_steps = 0
        prev_width = start_state["gripper"]["width"]
        grip_still_steps = 0

        for _ in range(steps):
            curr_full = self._measure_state()
            curr = curr_full["arm"]
            curr_width = curr_full["gripper"]["width"]
            if abs(curr_width - prev_width) < 0.08:
                grip_still_steps += 1
            else:
                grip_still_steps = 0
            prev_width = curr_width

            pos_err_cm = np.array(
                [
                    target["x"] - curr["x"],
                    target["y"] - curr["y"],
                    target["z"] - curr["z"],
                ],
                dtype=np.float64,
            )
            rot_err = np.array(
                [
                    wrap_angle_rad(target["roll"] - curr["roll"]),
                    wrap_angle_rad(target["pitch"] - curr["pitch"]),
                    wrap_angle_rad(target["yaw"] - curr["yaw"]),
                ],
                dtype=np.float64,
            )
            err_norm = float(np.linalg.norm(pos_err_cm)) + float(
                np.linalg.norm(rot_err) * 5.0
            )
            arm_reached = (
                np.linalg.norm(pos_err_cm) < 0.45 and np.linalg.norm(rot_err) < 0.05
            )
            grip_done = (not grip_changing) or (taken >= 8 and grip_still_steps >= 2)
            if arm_reached and grip_done and taken > 0:
                outcome = "reached"
                break
            if err_norm < best_err - 0.1:
                best_err = err_norm
                stall_steps = 0
            else:
                stall_steps += 1
                if stall_steps >= 10 and grip_done:
                    outcome = "stopped"
                    break

            pos_cmd = np.clip(pos_err_cm / 10.0, -1.0, 1.0)
            rot_cmd = np.clip(rot_err / 0.5, -1.0, 1.0)
            native = np.concatenate([pos_cmd, rot_cmd, [grip_cmd]]).astype(np.float32)
            obs, r, terminated, truncated, info = self._env.step(native)
            taken += 1
            reward = float(_to_numpy(r, np.float64).reshape(-1)[0])
            success = bool(_to_numpy(info.get("success", False), bool).reshape(-1)[0])
            done = bool(_to_numpy(terminated, bool).reshape(-1)[0]) or bool(
                _to_numpy(truncated, bool).reshape(-1)[0]
            )
            if done or success:
                done = True
                outcome = "done"
                break

        self._remaining_budget = max(self._remaining_budget - taken, 0)
        if self._remaining_budget <= 0 and not done:
            done = True
            outcome = "budget"
        return StepOutcome(
            state=self._measure_state(),
            images=[] if done else self._extract_images(obs),
            reward=1.0 if success else reward,
            done=done,
            success=success,
            outcome=outcome,
            native_steps=taken,
        )

    def close(self) -> None:
        env = self._env
        self._env = None
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
