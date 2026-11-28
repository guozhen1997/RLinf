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

"""RoboTwin multi-task dual-arm simulator adapter for VLM SFT data collection.

Supports multi-task suite presets (``robotwin_core``, ``robotwin_bimanual``,
``robotwin_all``) backed by official valid seeds from
``rlinf/envs/sim/robotwin/seeds/train_seeds.json`` as well as any individual
RoboTwin task name (e.g., ``adjust_bottle``, ``place_empty_cup``,
``handover_block``, ``lift_pot``).

Provides two expert waypoint sources:
1. RoboTwin HDF5 demonstration files (``--demo-dir``) in 6D Euler or 7D
   quaternion ``endpose`` format, segmented into relative dual-arm keyframes.
2. Live shadow rollout of each RoboTwin task's built-in scripted expert
   (``task.play_once()``) followed by keyframe segmentation and closed-loop
   macro-action replay via RoboTwin's motion planner (``mplib`` / ``curobo``).
"""

from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.models.embodiment.qwen_vlm.protocol import (
    ROBODOJO_CAMERAS,
    ROBODOJO_SCHEMA,
    round_state,
)
from toolkits.sim_sft_data.adapters.base import (
    BaseSimDataAdapter,
    EpisodeContext,
    StepOutcome,
    Waypoint,
)
from toolkits.sim_sft_data.keyframe import KeyframeConfig, segment_keyframes
from toolkits.sim_sft_data.schema import EpisodeSpec, SimSpec

ROBOTWIN_CAMERAS: tuple[str, ...] = ROBODOJO_CAMERAS
ROBOTWIN_ENVIRONMENT = """- head, left_wrist and right_wrist are the three cameras mounted on the bimanual tabletop rig.
- left_arm and right_arm control the two end-effectors in cm and radians; left_gripper and right_gripper control their finger widths in cm.
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet."""

ROBOTWIN_SUITES: dict[str, tuple[str, ...]] = {
    "robotwin_core": (
        "adjust_bottle",
        "place_empty_cup",
        "place_container_plate",
        "pick_dual_bottles",
        "move_can_pot",
        "lift_pot",
        "handover_block",
        "beat_block_hammer",
        "click_bell",
        "place_shoe",
    ),
    "robotwin_bimanual": (
        "pick_dual_bottles",
        "lift_pot",
        "handover_block",
        "handover_mic",
        "stack_blocks_two",
        "stack_bowls_two",
    ),
    "robotwin_all": (
        "adjust_bottle",
        "beat_block_hammer",
        "blocks_ranking_rgb",
        "click_bell",
        "handover_block",
        "handover_mic",
        "lift_pot",
        "move_can_pot",
        "move_pillbottle_pad",
        "move_stapler_pad",
        "pick_dual_bottles",
        "place_a2b_left",
        "place_a2b_right",
        "place_container_plate",
        "place_empty_cup",
        "place_mouse_pad",
        "place_phone_stand",
        "place_shoe",
        "put_bottles_dustbin",
        "shake_bottle",
        "stack_blocks_two",
        "stack_bowls_two",
    ),
}

ROBOTWIN_DEFAULT_INSTRUCTIONS: dict[str, str] = {
    "adjust_bottle": "pick up the bottle on the table head-up with the matching arm",
    "place_empty_cup": "pick up the empty cup and place it on the coaster",
    "place_container_plate": "pick up the container and place it onto the plate",
    "pick_dual_bottles": "pick up one bottle with each arm",
    "move_can_pot": "move the can next to the pot",
    "lift_pot": "grasp both handles and lift the pot with both arms",
    "handover_block": "hand over the red block from the left arm to the right arm and place it on the blue pad",
    "beat_block_hammer": "grab the hammer and beat the block on the table",
    "click_bell": "press the top center of the bell",
    "place_shoe": "pick up the shoe and place it on the mat",
    "stack_blocks_two": "stack the two blocks on top of each other",
    "stack_bowls_two": "stack the two bowls together",
}

_SEEDS_FILE = (
    Path(__file__).resolve().parents[3]
    / "rlinf"
    / "envs"
    / "sim"
    / "robotwin"
    / "seeds"
    / "train_seeds.json"
)


def resolve_robotwin_tasks(suite: str) -> list[str]:
    """Expand a RoboTwin suite preset or single task name into ordered tasks."""
    key = suite.strip()
    if key in ROBOTWIN_SUITES:
        return list(ROBOTWIN_SUITES[key])
    if key.lower() in ROBOTWIN_SUITES:
        return list(ROBOTWIN_SUITES[key.lower()])
    return [key]


def _load_valid_seeds(task_name: str, count: int, base_seed: int) -> list[int]:
    if _SEEDS_FILE.is_file():
        data = json.loads(_SEEDS_FILE.read_text(encoding="utf-8"))
        entry = data.get(task_name)
        if isinstance(entry, dict) and entry.get("success_seeds"):
            seeds = [int(s) for s in entry["success_seeds"]]
            return seeds[:count]
    return [base_seed + i for i in range(count)]


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return [
        float(cr * cp * cy + sr * sp * sy),
        float(sr * cp * cy - cr * sp * sy),
        float(cr * sp * cy + sr * cp * sy),
        float(cr * cp * sy - sr * sp * cy),
    ]


def _pose_row_to_arm_dict(row: np.ndarray) -> dict[str, float]:
    """Convert a 6D [x,y,z,r,p,y] or 7D [x,y,z,qw,qx,qy,qz] pose (m) to cm/rad."""
    arr = np.asarray(row, dtype=np.float64).reshape(-1)
    x_cm, y_cm, z_cm = arr[0] * 100.0, arr[1] * 100.0, arr[2] * 100.0
    if arr.shape[0] >= 7:
        w, x, y, z = arr[3], arr[4], arr[5], arr[6]
        roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    else:
        roll, pitch, yaw = float(arr[3]), float(arr[4]), float(arr[5])
    return {
        "x": float(x_cm),
        "y": float(y_cm),
        "z": float(z_cm),
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
    }


def _find_robotwin_demos(demo_dir: Path | None, task_name: str) -> list[Path]:
    if demo_dir is None or not demo_dir.is_dir():
        return []
    task_dir = demo_dir / task_name
    if task_dir.is_dir():
        return sorted(task_dir.rglob("*.hdf5"))
    matched = [
        p
        for p in sorted(demo_dir.rglob("*.hdf5"))
        if task_name.lower() in p.as_posix().lower()
    ]
    return matched


class RoboTwinSimDataAdapter(BaseSimDataAdapter):
    """Multi-task dual-arm RoboTwin adapter with HDF5 & scripted-expert replay."""

    sim_spec = SimSpec(
        sim_name="robotwin",
        action_schema=ROBODOJO_SCHEMA,
        cameras=ROBOTWIN_CAMERAS,
        environment_description=ROBOTWIN_ENVIRONMENT,
        default_camera_height=480,
        default_camera_width=640,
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
        self._task_name: str = ""
        self._task_args: dict[str, Any] = {}
        self._remaining_budget: int = int(
            self.extra_config.get("native_step_budget", 200)
        )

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
        tasks = resolve_robotwin_tasks(suite)
        selected = (
            list(range(len(tasks)))
            if task_ids is None
            else [tid for tid in task_ids if 0 <= tid < len(tasks)]
        )
        specs: list[EpisodeSpec] = []
        for task_id in selected:
            task_name = tasks[task_id]
            demo_files = _find_robotwin_demos(demo_dir, task_name)
            if demo_files:
                for trial_id, path in enumerate(demo_files[:max_trials_per_task]):
                    specs.append(
                        EpisodeSpec(
                            sim_name="robotwin",
                            suite=suite,
                            task_id=task_id,
                            trial_id=trial_id,
                            task_name=task_name,
                            seed=seed + trial_id,
                            demo_path=str(path),
                            demo_key=path.stem,
                        )
                    )
                continue

            valid_seeds = _load_valid_seeds(
                task_name, max_trials_per_task, seed + task_id * 1000
            )
            for trial_id, env_seed in enumerate(valid_seeds):
                specs.append(
                    EpisodeSpec(
                        sim_name="robotwin",
                        suite=suite,
                        task_id=task_id,
                        trial_id=trial_id,
                        task_name=task_name,
                        seed=env_seed,
                    )
                )
        return specs

    def _build_task_instance(self, task_name: str) -> Any:
        task_module = importlib.import_module(f"envs.{task_name}")
        task_cls = getattr(task_module, task_name)
        return task_cls()

    def _load_task_args(
        self, task_name: str, assets_path: str | None
    ) -> dict[str, Any]:
        """Build RoboTwin setup_demo kwargs from task_config YAML + embodiment files."""
        import yaml

        if "task_config" in self.extra_config:
            return copy.deepcopy(self.extra_config["task_config"])

        repo_root = Path(assets_path) if assets_path else Path.cwd()
        cfg_name = str(self.extra_config.get("config_name", "demo_clean"))
        cfg_file = repo_root / "task_config" / f"{cfg_name}.yml"
        if cfg_file.is_file():
            args = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        else:
            args = {}
        args["task_name"] = task_name
        args.setdefault("planner_backend", "mplib")
        args.setdefault("render_freq", 0)
        args.setdefault(
            "domain_randomization",
            {
                "random_background": False,
                "cluttered_table": False,
                "clean_background_rate": 1,
                "random_head_camera_dis": 0,
                "random_table_height": 0,
                "random_light": False,
                "crazy_random_light_rate": 0,
            },
        )
        args.setdefault(
            "camera",
            {
                "head_camera_type": "D435",
                "wrist_camera_type": "D435",
                "collect_head_camera": True,
                "collect_wrist_camera": True,
            },
        )
        args.setdefault("data_type", {"rgb": True, "endpose": True, "qpos": True})
        args["data_type"]["rgb"] = True
        args["data_type"]["endpose"] = True
        args["camera"]["collect_head_camera"] = True
        args["camera"]["collect_wrist_camera"] = True

        if "embodiment" in self.extra_config:
            args["embodiment"] = list(self.extra_config["embodiment"])
        if "planner_backend" in self.extra_config:
            args["planner_backend"] = str(self.extra_config["planner_backend"])

        emb_cfg_path = repo_root / "task_config" / "_embodiment_config.yml"
        if emb_cfg_path.is_file() and "left_robot_file" not in args:
            emb_types = yaml.safe_load(emb_cfg_path.read_text(encoding="utf-8")) or {}
            embodiment = args.get("embodiment") or ["aloha-agilex"]
            if len(embodiment) == 1:
                robot_file = emb_types[embodiment[0]]["file_path"]
                args["left_robot_file"] = robot_file
                args["right_robot_file"] = robot_file
                args["dual_arm_embodied"] = True
                args["embodiment_name"] = str(embodiment[0])
            elif len(embodiment) == 3:
                args["left_robot_file"] = emb_types[embodiment[0]]["file_path"]
                args["right_robot_file"] = emb_types[embodiment[1]]["file_path"]
                args["embodiment_dis"] = embodiment[2]
                args["dual_arm_embodied"] = False
                args["embodiment_name"] = f"{embodiment[0]}+{embodiment[1]}"
            for side in ("left", "right"):
                rfile = Path(args[f"{side}_robot_file"])
                if not rfile.is_absolute():
                    rfile = repo_root / rfile
                args[f"{side}_embodiment_config"] = yaml.safe_load(
                    (rfile / "config.yml").read_text(encoding="utf-8")
                )
        return args

    def _measure_state(self) -> dict[str, dict[str, float]]:
        obs = self._env.get_obs()
        endpose = obs.get("endpose", {})
        left_pose = np.asarray(endpose["left_endpose"], dtype=np.float64)
        right_pose = np.asarray(endpose["right_endpose"], dtype=np.float64)
        left_grip = float(endpose.get("left_gripper", 1.0)) * 8.0
        right_grip = float(endpose.get("right_gripper", 1.0)) * 8.0
        return round_state(
            {
                "left_arm": _pose_row_to_arm_dict(left_pose),
                "right_arm": _pose_row_to_arm_dict(right_pose),
                "left_gripper": {"width": left_grip},
                "right_gripper": {"width": right_grip},
            }
        )

    def _extract_images(self, obs: dict[str, Any]) -> list[np.ndarray]:
        cams = obs.get("observation", {})
        key_map = {
            "head": "head_camera",
            "left_wrist": "left_camera",
            "right_wrist": "right_camera",
        }
        images: list[np.ndarray] = []
        for cam in self.sim_spec.cameras:
            raw_key = key_map.get(cam, cam)
            rgb = cams.get(raw_key, {}).get("rgb")
            if rgb is not None:
                images.append(np.asarray(rgb, dtype=np.uint8)[..., :3].copy())
            else:
                images.append(
                    np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
                )
        return images

    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        try:
            from envs.camera import Camera
        except ImportError as exc:
            raise ModuleNotFoundError(
                "RoboTwin is not installed in this Python environment. "
                "Install it with `bash requirements/install.sh embodied --env robotwin`."
            ) from exc

        from rlinf.envs.sim.robotwin.robotwin_env import (
            CAMERA_NEAR_ARG,
            DEFAULT_CAMERA_NEAR,
            install_camera_near_plane,
        )

        self.close()
        assets_path = self.extra_config.get(
            "assets_path", os.environ.get("ASSETS_PATH")
        )
        if assets_path:
            os.environ["ASSETS_PATH"] = str(assets_path)
        install_camera_near_plane(Camera)

        self._task_name = spec.task_name or spec.suite
        self._env = self._build_task_instance(self._task_name)
        self._task_args = self._load_task_args(self._task_name, assets_path)
        self._task_args["task_name"] = self._task_name
        self._task_args.setdefault(CAMERA_NEAR_ARG, DEFAULT_CAMERA_NEAR)
        self._env.setup_demo(
            now_ep_num=spec.trial_id, seed=spec.seed, **self._task_args
        )
        self._remaining_budget = int(self.extra_config.get("native_step_budget", 200))

        obs = self._env.get_obs()
        instruction = getattr(
            self._env, "instruction", None
        ) or ROBOTWIN_DEFAULT_INSTRUCTIONS.get(
            self._task_name, f"Complete the RoboTwin task {self._task_name}."
        )
        return EpisodeContext(
            spec=spec,
            instruction=str(instruction),
            source_type="hdf5_demo" if spec.demo_path else "scripted_expert",
            initial_state=self._measure_state(),
            initial_images=self._extract_images(obs),
            extra={"task_name": self._task_name},
        )

    def _extract_hdf5_waypoints(
        self, demo_path: str, keyframe_cfg: KeyframeConfig
    ) -> list[Waypoint]:
        import h5py

        with h5py.File(demo_path, "r") as hf:
            left_pose = np.asarray(hf["endpose"]["left_endpose"], dtype=np.float64)
            right_pose = np.asarray(hf["endpose"]["right_endpose"], dtype=np.float64)
            left_grip = np.asarray(hf["endpose"]["left_gripper"], dtype=np.float64)
            right_grip = np.asarray(hf["endpose"]["right_gripper"], dtype=np.float64)

        dense_states: list[dict[str, dict[str, float]]] = []
        for t in range(len(left_pose)):
            dense_states.append(
                round_state(
                    {
                        "left_arm": _pose_row_to_arm_dict(left_pose[t]),
                        "right_arm": _pose_row_to_arm_dict(right_pose[t]),
                        "left_gripper": {"width": float(left_grip[t]) * 8.0},
                        "right_gripper": {"width": float(right_grip[t]) * 8.0},
                    }
                )
            )
        kf_indices = segment_keyframes(dense_states, ROBODOJO_SCHEMA, keyframe_cfg)
        return [
            Waypoint(target_state=dense_states[i], phase_tag="hdf5_move")
            for i in kf_indices
        ]

    def plan_waypoints(
        self,
        ctx: EpisodeContext,
        keyframe_cfg: KeyframeConfig,
    ) -> list[Waypoint]:
        if ctx.spec.demo_path:
            return self._extract_hdf5_waypoints(ctx.spec.demo_path, keyframe_cfg)

        # Record a dense trajectory from RoboTwin's native scripted expert on a
        # shadow run, segment into macro keyframes, then reset to the exact seed.
        if self._env is None or not hasattr(self._env, "play_once"):
            raise NotImplementedError(
                "RoboTwinSimDataAdapter requires either --demo-dir with HDF5 "
                "episodes or a live RoboTwin task instance exposing play_once()."
            )
        dense_states: list[dict[str, dict[str, float]]] = [self._measure_state()]
        orig_move = self._env.move

        def _recording_move(
            actions_by_arm1: Any,
            actions_by_arm2: Any = None,
            save_freq: int = -1,
        ) -> Any:
            if actions_by_arm2 is None and isinstance(actions_by_arm1, tuple):
                arm_tag, acts = actions_by_arm1
                out = None
                for act in acts:
                    out = orig_move((arm_tag, [act]), None, save_freq=save_freq)
                    dense_states.append(self._measure_state())
                return out
            if isinstance(actions_by_arm1, tuple) and isinstance(
                actions_by_arm2, tuple
            ):
                t1, a1 = actions_by_arm1
                t2, a2 = actions_by_arm2
                max_len = max(len(a1), len(a2))
                out = None
                for i in range(max_len):
                    p1 = (t1, [a1[i]]) if i < len(a1) else None
                    p2 = (t2, [a2[i]]) if i < len(a2) else None
                    if p1 is not None and p2 is not None:
                        out = orig_move(p1, p2, save_freq=save_freq)
                    elif p1 is not None:
                        out = orig_move(p1, None, save_freq=save_freq)
                    elif p2 is not None:
                        out = orig_move(p2, None, save_freq=save_freq)
                    dense_states.append(self._measure_state())
                return out
            out = orig_move(actions_by_arm1, actions_by_arm2, save_freq=save_freq)
            dense_states.append(self._measure_state())
            return out

        self._env.move = _recording_move
        try:
            self._env.play_once()
        finally:
            self._env.move = orig_move

        # Reset environment cleanly to the exact same seed before closed-loop replay.
        self._env.close_env()
        self._env.setup_demo(
            now_ep_num=ctx.spec.trial_id, seed=ctx.spec.seed, **self._task_args
        )
        if len(dense_states) <= 1:
            return []
        kf_indices = segment_keyframes(dense_states, ROBODOJO_SCHEMA, keyframe_cfg)
        return [
            Waypoint(target_state=dense_states[i], phase_tag="expert_move")
            for i in kf_indices
        ]

    def execute_macro_action(
        self,
        action: dict[str, dict[str, float]],
    ) -> StepOutcome:
        if self._env is None:
            raise RuntimeError("RoboTwin episode must be opened before stepping.")

        taken = 0
        curr_state = self._measure_state()
        for arm_tag, arm_key, grip_key in (
            ("left", "left_arm", "left_gripper"),
            ("right", "right_arm", "right_gripper"),
        ):
            arm_delta = action[arm_key]
            moved = any(
                abs(float(arm_delta[k])) > 1e-3
                for k in ("x", "y", "z", "roll", "pitch", "yaw")
            )
            if moved:
                tx = (curr_state[arm_key]["x"] + float(arm_delta["x"])) / 100.0
                ty = (curr_state[arm_key]["y"] + float(arm_delta["y"])) / 100.0
                tz = (curr_state[arm_key]["z"] + float(arm_delta["z"])) / 100.0
                tr = curr_state[arm_key]["roll"] + float(arm_delta["roll"])
                tp = curr_state[arm_key]["pitch"] + float(arm_delta["pitch"])
                tyaw = curr_state[arm_key]["yaw"] + float(arm_delta["yaw"])
                target_pose = [tx, ty, tz, *_rpy_to_quat_wxyz(tr, tp, tyaw)]
                self._env.move(self._env.move_to_pose(arm_tag, target_pose))
                taken += 1
            grip_delta = float(action[grip_key]["width"])
            if grip_delta > 0.5:
                self._env.move(self._env.open_gripper(arm_tag=arm_tag))
                taken += 1
            elif grip_delta < -0.5:
                self._env.move(self._env.close_gripper(arm_tag=arm_tag))
                taken += 1

        self._remaining_budget = max(self._remaining_budget - taken, 0)
        success = bool(self._env.check_success())
        done = success or self._remaining_budget <= 0
        obs = self._env.get_obs()
        return StepOutcome(
            state=self._measure_state(),
            images=[] if done else self._extract_images(obs),
            reward=1.0 if success else 0.0,
            done=done,
            success=success,
            outcome="done" if success else ("budget" if done else "reached"),
            native_steps=taken,
        )

    def close(self) -> None:
        env = self._env
        self._env = None
        if env is not None:
            try:
                if hasattr(env, "close_env"):
                    env.close_env()
                elif hasattr(env, "close"):
                    env.close()
            except Exception:
                pass
