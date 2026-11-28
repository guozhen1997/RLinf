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

"""RoboDojo multi-task dual-arm Isaac/cuRobo adapter for VLM SFT collection.

Supports multi-task suite presets (``robodojo_core``, ``robodojo_bimanual``)
covering official RoboDojo ARX-X5 tasks as well as any individual RoboDojo
task name (e.g., ``put_bottles_into_dustbin``, ``stack_blocks``,
``stack_bowls``, ``hang_mugs``, ``pack_objects_into_box``, ``organize_table``).

Connects directly to ``robodojo_runtime.bridge.VectorEnv`` / ``NativeEnv`` and
executes validated ``ROBODOJO_SCHEMA`` relative dual-arm macro-actions through
``env.robot_manager.solve_ik`` + interpolated joint target stepping.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.envs.sim.robodojo.vlm_action import validate_action
from rlinf.models.embodiment.qwen_vlm.protocol import (
    ROBODOJO_CAMERAS,
    ROBODOJO_ENVIRONMENT,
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
from toolkits.sim_sft_data.perturbation import PerturbationEvent
from toolkits.sim_sft_data.schema import EpisodeSpec, SimSpec

ROBODOJO_SUITES: dict[str, tuple[str, ...]] = {
    "robodojo_core": (
        "general_pickup",
        "put_bottles_into_dustbin",
        "stack_bowls",
        "pack_objects_into_box",
        "stack_blocks",
        "hang_mugs",
        "organize_table",
        "fold_clothes",
        "align_blocks",
        "store_tools_in_toolbox",
    ),
    "robodojo_bimanual": (
        "put_bottles_into_dustbin",
        "pack_objects_into_box",
        "fold_clothes",
        "store_laptop_and_headphones",
        "hang_mugs",
        "stack_bowls",
    ),
}

ROBODOJO_DEFAULT_INSTRUCTIONS: dict[str, str] = {
    "general_pickup": "pick up the target object from the table by at least 10 cm",
    "put_bottles_into_dustbin": "pick up the bottles from the table with both arms and place them into the dustbin",
    "stack_blocks": "stack the blocks neatly on the table",
    "stack_bowls": "stack the bowls together on the table",
    "hang_mugs": "pick up the mugs and hang them on the mug rack",
    "pack_objects_into_box": "pack the objects on the table into the box",
    "organize_table": "organize the objects on the table into their target zones",
    "fold_clothes": "fold the garment neatly on the table using both arms",
    "align_blocks": "align the blocks neatly in a row",
    "store_tools_in_toolbox": "place the tools into the toolbox",
    "swap_blocks": "swap the positions of the two blocks using both arms",
}

_EVAL_SEEDS_FILE = (
    Path(__file__).resolve().parents[3]
    / "rlinf"
    / "envs"
    / "sim"
    / "robodojo"
    / "seeds"
    / "eval_seeds.json"
)
_GRIP_OPEN_JOINT = 0.044
_GRIP_SPAN_CM = 8.0


def resolve_robodojo_tasks(suite: str) -> list[str]:
    """Expand a RoboDojo suite preset or single task name into ordered tasks."""
    key = suite.strip()
    if key in ROBODOJO_SUITES:
        return list(ROBODOJO_SUITES[key])
    if key.lower() in ROBODOJO_SUITES:
        return list(ROBODOJO_SUITES[key.lower()])
    return [key]


def _load_robodojo_seeds(task_name: str, count: int, base_seed: int) -> list[int]:
    if _EVAL_SEEDS_FILE.is_file():
        data = json.loads(_EVAL_SEEDS_FILE.read_text(encoding="utf-8"))
        entry = data.get(task_name)
        if isinstance(entry, dict) and entry.get("success_seeds"):
            return [int(s) for s in entry["success_seeds"][:count]]
    return [base_seed + i for i in range(count)]


def _quat_wxyz_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = [float(v) for v in quat]
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _find_robodojo_demos(demo_dir: Path | None, task_name: str) -> list[Path]:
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


class RoboDojoSimDataAdapter(BaseSimDataAdapter):
    """Multi-task dual-arm RoboDojo adapter using ``robodojo_runtime``."""

    sim_spec = SimSpec(
        sim_name="robodojo",
        action_schema=ROBODOJO_SCHEMA,
        cameras=ROBODOJO_CAMERAS,
        environment_description=ROBODOJO_ENVIRONMENT,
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
        self._bridge: Any = None
        self._active_task: str | None = None
        self._gripper_closed: dict[str, bool] = {"left": False, "right": False}
        self._remaining_budget: int = int(
            self.extra_config.get("native_step_budget", 700)
        )
        self._interp_steps: int = int(self.extra_config.get("interp_steps", 15))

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
        tasks = resolve_robodojo_tasks(suite)
        selected = (
            list(range(len(tasks)))
            if task_ids is None
            else [tid for tid in task_ids if 0 <= tid < len(tasks)]
        )
        specs: list[EpisodeSpec] = []
        for task_id in selected:
            task_name = tasks[task_id]
            demos = _find_robodojo_demos(demo_dir, task_name)
            if demos:
                for trial_id, path in enumerate(demos[:max_trials_per_task]):
                    specs.append(
                        EpisodeSpec(
                            sim_name="robodojo",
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

            seeds = _load_robodojo_seeds(
                task_name, max_trials_per_task, seed + task_id * 1000
            )
            for trial_id, layout_id in enumerate(seeds):
                specs.append(
                    EpisodeSpec(
                        sim_name="robodojo",
                        suite=suite,
                        task_id=task_id,
                        trial_id=trial_id,
                        task_name=task_name,
                        seed=layout_id,
                    )
                )
        return specs

    def _sub_env(self) -> Any:
        return self._bridge.envs[0]

    def _native_env(self) -> Any:
        return self._sub_env().env

    def _measure_state(self, native_obs: dict[str, Any]) -> dict[str, dict[str, float]]:
        st = native_obs["state"]
        state_out: dict[str, dict[str, float]] = {}
        for arm_prefix, arm_key, grip_key in (
            ("left", "left_arm", "left_gripper"),
            ("right", "right_arm", "right_gripper"),
        ):
            ee = np.asarray(st[f"{arm_prefix}_ee_pose"], dtype=np.float64).reshape(-1)
            roll, pitch, yaw = _quat_wxyz_to_rpy(ee[3:7])
            grip_j = float(
                np.asarray(
                    st[f"{arm_prefix}_ee_joint_state"], dtype=np.float64
                ).reshape(-1)[0]
            )
            width_cm = float(
                np.clip(grip_j / _GRIP_OPEN_JOINT, 0.0, 1.0) * _GRIP_SPAN_CM
            )
            state_out[arm_key] = {
                "x": float(ee[0] * 100.0),
                "y": float(ee[1] * 100.0),
                "z": float(ee[2] * 100.0),
                "roll": roll,
                "pitch": pitch,
                "yaw": yaw,
            }
            state_out[grip_key] = {"width": width_cm}
        return round_state(state_out)

    def _extract_images(self, native_obs: dict[str, Any]) -> list[np.ndarray]:
        vision = native_obs.get("vision", {})
        images: list[np.ndarray] = []
        for cam_key in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            color = vision.get(cam_key, {}).get("color")
            if color is not None:
                images.append(np.asarray(color, dtype=np.uint8)[..., :3].copy())
            else:
                images.append(
                    np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
                )
        return images

    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        try:
            from robodojo_runtime.bridge import VectorEnv
        except ImportError as exc:
            raise ModuleNotFoundError(
                "rlinf-robodojo-runtime is not installed in this Python environment. "
                "Install the RoboDojo runtime and Isaac Sim environment first."
            ) from exc

        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "Y")
        assets_path = self.extra_config.get(
            "assets_path", os.environ.get("ROBODOJO_ASSETS_ROOT")
        )
        if assets_path:
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets_path)

        task_name = spec.task_name or spec.suite
        if self._bridge is None or self._active_task != task_name:
            self.close()
            task_cfg = copy.deepcopy(
                self.extra_config.get(
                    "task_config",
                    {
                        "task_name": task_name,
                        "env_cfg_type": "arx_x5",
                        "headless": True,
                        "cuda_device": int(self.extra_config.get("cuda_device", 0)),
                        "action_dims": [6, 6, 1, 1],
                        "random": False,
                        "max_episode_steps": int(
                            self.extra_config.get("native_step_budget", 700)
                        ),
                        "save_dir": str(
                            self.extra_config.get("save_dir", "/tmp/robodojo_sft")
                        ),
                    },
                )
            )
            task_cfg["task_name"] = task_name
            self._bridge = VectorEnv(
                task_config=task_cfg, n_envs=1, env_seeds=[spec.seed]
            )
            self._active_task = task_name
        self._bridge.reset(env_seeds=[spec.seed])
        self._gripper_closed = {"left": False, "right": False}

        self._remaining_budget = int(self.extra_config.get("native_step_budget", 700))
        native_obs = self._sub_env().get_native_obs()
        instruction = str(
            native_obs.get("instruction")
            or ROBODOJO_DEFAULT_INSTRUCTIONS.get(
                task_name, f"Complete the RoboDojo task {task_name}."
            )
        )
        return EpisodeContext(
            spec=spec,
            instruction=instruction,
            source_type="hdf5_demo" if spec.demo_path else "privileged_planner",
            initial_state=self._measure_state(native_obs),
            initial_images=self._extract_images(native_obs),
            extra={"task_name": task_name, "layout_id": spec.seed},
        )

    def _get_obj_pos_cm(self, label: str) -> np.ndarray | None:
        lm = self._native_env().scene_manager.layout_manager
        pos, _ = lm.get_instance_pose(env_idx=0, label=label)
        if pos is None:
            return None
        if hasattr(pos, "detach"):
            pos = pos.detach().cpu().numpy()
        arr = np.asarray(pos, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            return None
        return arr[:3] * 100.0

    def _get_obj_bbox_center_and_height_cm(
        self, label: str
    ) -> tuple[np.ndarray, float] | None:
        pos = self._get_obj_pos_cm(label)
        if pos is None:
            return None
        lm = self._native_env().scene_manager.layout_manager
        inst_name = lm.get_instance_name(0, label)
        if inst_name is None:
            return pos, 4.0
        try:
            verts = lm.get_instance_bbox_vertices(inst_name, 0)
            if hasattr(verts, "detach"):
                verts = verts.detach().cpu().numpy()
            pts = np.asarray(verts, dtype=np.float64).reshape(-1, 3) * 100.0
            height = float(pts[:, 2].max() - pts[:, 2].min())
            return pos, height
        except Exception:
            return pos, 4.0

    def _append_pick_place(
        self,
        waypoints: list[Waypoint],
        state: dict[str, dict[str, float]],
        src_cm: np.ndarray,
        dst_cm: np.ndarray,
        *,
        grasp_z_offset: float = 14.5,
        place_z_offset: float = 18.0,
        lift_margin: float = 28.0,
        grasp_pitch: float = 1.50,
    ) -> dict[str, dict[str, float]]:
        ox, oy, oz = [float(v) for v in src_cm]
        bx, by, bz = [float(v) for v in dst_cm]
        # ARX-X5 left arm sits at x=-30 cm and right arm at x=+30 cm.
        arm_key, grip_key = (
            ("left_arm", "left_gripper")
            if ox <= 0.0
            else ("right_arm", "right_gripper")
        )
        z_lift = max(oz, bz) + lift_margin
        for phase, xyz, grip_w, grip_override in (
            ("approach_obj", (ox, oy, oz + grasp_z_offset + 12.0), 8.0, None),
            ("pre_grasp", (ox, oy, oz + grasp_z_offset), 8.0, None),
            ("grasp", (ox, oy, oz + grasp_z_offset), 0.0, {grip_key: -8.0}),
            ("lift", (ox, oy, z_lift), 0.0, None),
            ("transit", (bx, by, z_lift), 0.0, None),
            ("pre_place", (bx, by, bz + place_z_offset), 0.0, None),
            ("release", (bx, by, bz + place_z_offset), 8.0, {grip_key: 8.0}),
            ("retreat", (bx, by, z_lift), 8.0, None),
        ):
            nxt = copy.deepcopy(state)
            nxt[arm_key]["x"], nxt[arm_key]["y"], nxt[arm_key]["z"] = xyz
            nxt[arm_key]["pitch"] = grasp_pitch
            nxt[grip_key]["width"] = grip_w
            waypoints.append(
                Waypoint(
                    target_state=round_state(nxt),
                    phase_tag=phase,
                    explicit_gripper_delta=grip_override,
                )
            )
            state = nxt
        return state

    def _plan_dustbin_waypoints(
        self, init_state: dict[str, dict[str, float]]
    ) -> list[Waypoint]:
        """Dual-arm privileged planner for ``put_bottles_into_dustbin``."""
        bin_cm = self._get_obj_pos_cm("dustbin")
        if bin_cm is None:
            return []
        waypoints: list[Waypoint] = []
        state = copy.deepcopy(init_state)
        for i in range(4):
            b_cm = self._get_obj_pos_cm(f"bottle{i}")
            if b_cm is None:
                continue
            state = self._append_pick_place(
                waypoints,
                state,
                b_cm,
                bin_cm,
                grasp_z_offset=14.0,
                place_z_offset=28.0,
                lift_margin=32.0,
            )
        # RoboDojo requires all arms back to origin pose for success.
        waypoints.append(
            Waypoint(target_state=round_state(init_state), phase_tag="return_origin")
        )
        return waypoints

    def _plan_general_pickup_waypoints(
        self, init_state: dict[str, dict[str, float]]
    ) -> list[Waypoint]:
        """Privileged planner for ``general_pickup`` (lift target by >=10 cm)."""
        info = self._get_obj_bbox_center_and_height_cm("target")
        if info is None:
            return []
        obj_cm, height_cm = info
        ox, oy, oz = [float(v) for v in obj_cm]
        arm_key, grip_key = (
            ("left_arm", "left_gripper")
            if ox <= 0.0
            else ("right_arm", "right_gripper")
        )
        # ARX-X5 flange sits ~14.5 cm above fingertip center; pitch=1.50 keeps top-down alignment without gimbal lock.
        dz = 14.5
        z_top = oz + 0.5 * height_cm
        waypoints: list[Waypoint] = []
        state = copy.deepcopy(init_state)
        for phase, xyz, grip_w, grip_override in (
            (
                "approach_obj",
                (ox, oy, max(oz + dz + 10.0, z_top + dz + 6.0)),
                8.0,
                None,
            ),
            ("pre_grasp", (ox, oy, oz + dz), 8.0, None),
            ("grasp", (ox, oy, oz + dz), 0.0, {grip_key: -8.0}),
            ("lift", (ox, oy, oz + dz + 18.0), 0.0, None),
        ):
            nxt = copy.deepcopy(state)
            nxt[arm_key]["x"], nxt[arm_key]["y"], nxt[arm_key]["z"] = xyz
            nxt[arm_key]["pitch"] = 1.50
            nxt[grip_key]["width"] = grip_w
            waypoints.append(
                Waypoint(
                    target_state=round_state(nxt),
                    phase_tag=phase,
                    explicit_gripper_delta=grip_override,
                )
            )
            state = nxt
        return waypoints

    def _plan_stack_blocks_waypoints(
        self, init_state: dict[str, dict[str, float]]
    ) -> list[Waypoint]:
        """Dual-arm privileged planner for ``stack_blocks`` (block_0..2)."""
        b0 = self._get_obj_bbox_center_and_height_cm("block_0")
        b1 = self._get_obj_bbox_center_and_height_cm("block_1")
        b2 = self._get_obj_bbox_center_and_height_cm("block_2")
        if b0 is None or b1 is None or b2 is None:
            return []
        base_cm, h0 = b0
        waypoints: list[Waypoint] = []
        state = copy.deepcopy(init_state)
        for idx, (src_cm, h_src) in enumerate((b1, b2), start=1):
            dst = base_cm.copy()
            dst[2] += idx * max(h0, h_src, 3.5)
            state = self._append_pick_place(
                waypoints,
                state,
                src_cm,
                dst,
                grasp_z_offset=14.5,
                place_z_offset=16.5,
                lift_margin=26.0,
            )
        waypoints.append(
            Waypoint(target_state=round_state(init_state), phase_tag="return_origin")
        )
        return waypoints

    def _plan_stack_bowls_waypoints(
        self, init_state: dict[str, dict[str, float]]
    ) -> list[Waypoint]:
        """Dual-arm privileged planner for ``stack_bowls``."""
        base_cm = self._get_obj_pos_cm("bowl0")
        if base_cm is None:
            return []
        waypoints: list[Waypoint] = []
        state = copy.deepcopy(init_state)
        for idx, label in enumerate(("bowl1", "bowl2"), start=1):
            b_cm = self._get_obj_pos_cm(label)
            if b_cm is None:
                continue
            dst = base_cm.copy()
            dst[2] += idx * 3.5
            state = self._append_pick_place(
                waypoints,
                state,
                b_cm,
                dst,
                grasp_z_offset=14.0,
                place_z_offset=22.0,
                lift_margin=28.0,
            )
        waypoints.append(
            Waypoint(target_state=round_state(init_state), phase_tag="return_origin")
        )
        return waypoints

    def _plan_pack_box_waypoints(
        self, init_state: dict[str, dict[str, float]]
    ) -> list[Waypoint]:
        """Dual-arm privileged planner for ``pack_objects_into_box``."""
        box_cm = self._get_obj_pos_cm("box")
        if box_cm is None:
            return []
        lm = self._native_env().scene_manager.layout_manager
        labels = [
            lbl
            for lbl in lm.get_labels_by_prefix(0, "")
            if lbl not in ("box", "table", "ground") and not lbl.startswith("table")
        ]
        waypoints: list[Waypoint] = []
        state = copy.deepcopy(init_state)
        for lbl in labels:
            o_cm = self._get_obj_pos_cm(lbl)
            if o_cm is None:
                continue
            state = self._append_pick_place(
                waypoints,
                state,
                o_cm,
                box_cm,
                grasp_z_offset=14.0,
                place_z_offset=26.0,
                lift_margin=30.0,
            )
        waypoints.append(
            Waypoint(target_state=round_state(init_state), phase_tag="return_origin")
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
                left_pose = np.asarray(hf["left_eef_pose"], dtype=np.float64)
                right_pose = np.asarray(hf["right_eef_pose"], dtype=np.float64)
                left_grip = np.asarray(hf["left_gripper_width"], dtype=np.float64)
                right_grip = np.asarray(hf["right_gripper_width"], dtype=np.float64)

            dense_states = [
                round_state(
                    {
                        "left_arm": {
                            "x": left_pose[t, 0] * 100.0,
                            "y": left_pose[t, 1] * 100.0,
                            "z": left_pose[t, 2] * 100.0,
                            "roll": left_pose[t, 3],
                            "pitch": left_pose[t, 4],
                            "yaw": left_pose[t, 5],
                        },
                        "right_arm": {
                            "x": right_pose[t, 0] * 100.0,
                            "y": right_pose[t, 1] * 100.0,
                            "z": right_pose[t, 2] * 100.0,
                            "roll": right_pose[t, 3],
                            "pitch": right_pose[t, 4],
                            "yaw": right_pose[t, 5],
                        },
                        "left_gripper": {"width": float(left_grip[t]) * 100.0},
                        "right_gripper": {"width": float(right_grip[t]) * 100.0},
                    }
                )
                for t in range(len(left_pose))
            ]
            kf_indices = segment_keyframes(dense_states, ROBODOJO_SCHEMA, keyframe_cfg)
            return [
                Waypoint(target_state=dense_states[i], phase_tag="hdf5_move")
                for i in kf_indices
            ]

        if self._active_task == "put_bottles_into_dustbin":
            return self._plan_dustbin_waypoints(ctx.initial_state)
        if self._active_task == "general_pickup":
            return self._plan_general_pickup_waypoints(ctx.initial_state)
        if self._active_task == "stack_blocks":
            return self._plan_stack_blocks_waypoints(ctx.initial_state)
        if self._active_task == "stack_bowls":
            return self._plan_stack_bowls_waypoints(ctx.initial_state)
        if self._active_task in (
            "pack_objects_into_box",
            "pack_objects_into_box_random",
        ):
            return self._plan_pack_box_waypoints(ctx.initial_state)

        raise NotImplementedError(
            f"RoboDojo task {self._active_task!r} requires --demo-dir with "
            "RoboDojo HDF5 trajectories (or extend the privileged planner for "
            "this task)."
        )

    def plan_recovery_waypoints(
        self,
        ctx: EpisodeContext,
        current_state: dict[str, dict[str, float]],
        remaining_waypoints: list[Waypoint],
        event: PerturbationEvent,
    ) -> list[Waypoint]:
        if (
            ctx.source_type == "privileged_planner"
            and self._active_task == "general_pickup"
        ):
            recovered: list[Waypoint] = []
            grip_key = event.gripper_part or (
                "left_gripper" if event.target_part == "left_arm" else "right_gripper"
            )
            if (
                event.mode == "premature_close"
                or current_state[grip_key]["width"] < 5.0
            ):
                open_st = copy.deepcopy(current_state)
                open_st[grip_key]["width"] = 8.0
                recovered.append(
                    Waypoint(
                        target_state=round_state(open_st),
                        phase_tag="recovery_open",
                        explicit_gripper_delta={grip_key: 8.0},
                    )
                )
            fresh = self._plan_general_pickup_waypoints(current_state)
            if fresh:
                fresh[0].phase_tag = "recovery_realign"
            recovered.extend(fresh)
            return recovered
        return super().plan_recovery_waypoints(
            ctx, current_state, remaining_waypoints, event
        )

    def _find_arm_robot(self, arm_prefix: str) -> Any:
        for robot in self._native_env().robot_manager.robot_list:
            if getattr(robot, "type", None) != "target":
                continue
            if str(robot.arm_name).split("_")[0] == arm_prefix:
                return robot
        return None

    def execute_macro_action(
        self,
        action: dict[str, dict[str, float]],
    ) -> StepOutcome:
        validate_action(action)
        if self._bridge is None:
            raise RuntimeError("RoboDojo episode must be opened before stepping.")

        sub_env = self._sub_env()
        env = self._native_env()
        native_obs = sub_env.get_native_obs()
        curr_state = self._measure_state(native_obs)

        curr_joints: dict[str, np.ndarray] = {}
        target_joints: dict[str, np.ndarray] = {}
        target_grips: dict[str, float] = {}

        for arm_prefix, arm_key, grip_key in (
            ("left", "left_arm", "left_gripper"),
            ("right", "right_arm", "right_gripper"),
        ):
            robot = self._find_arm_robot(arm_prefix)
            q_cur = np.asarray(
                env.robot_manager.get_joint(robot, env_idx_list=[0])[0],
                dtype=np.float64,
            )[:6]
            curr_joints[arm_prefix] = q_cur
            target_joints[arm_prefix] = q_cur.copy()

            arm_delta = action[arm_key]
            moved = any(
                abs(float(arm_delta[a])) > 1e-4
                for a in ("x", "y", "z", "roll", "pitch", "yaw")
            )
            if moved:
                tx = (curr_state[arm_key]["x"] + float(arm_delta["x"])) / 100.0
                ty = (curr_state[arm_key]["y"] + float(arm_delta["y"])) / 100.0
                tz = (curr_state[arm_key]["z"] + float(arm_delta["z"])) / 100.0
                tr = curr_state[arm_key]["roll"] + float(arm_delta["roll"])
                tp = curr_state[arm_key]["pitch"] + float(arm_delta["pitch"])
                tyaw = curr_state[arm_key]["yaw"] + float(arm_delta["yaw"])
                q_wxyz = _rpy_to_quat_wxyz(tr, tp, tyaw)
                res = env.robot_manager.solve_ik(
                    target_pose=[tx, ty, tz, *q_wxyz.tolist()],
                    env_idx=0,
                    robot=robot,
                )
                if res is not None and res.get("status") == "Success":
                    jvals = res.get("joint_value")
                    if jvals is None:
                        jvals = res.get("joint_positions")
                    if jvals is not None:
                        target_joints[arm_prefix] = np.asarray(jvals, dtype=np.float64)[
                            :6
                        ]

            grip_delta = float(action[grip_key]["width"])
            if grip_delta > 0.5:
                target_grips[arm_prefix] = _GRIP_OPEN_JOINT
            elif grip_delta < -0.5:
                target_grips[arm_prefix] = 0.0
            else:
                target_grips[arm_prefix] = float(
                    np.asarray(
                        native_obs["state"][f"{arm_prefix}_ee_joint_state"]
                    ).reshape(-1)[0]
                )

        n_steps = min(self._interp_steps, max(self._remaining_budget, 0))
        taken = 0
        success = False
        for step_i in range(1, n_steps + 1):
            alpha = step_i / max(n_steps, 1)
            cmd = {
                "left_arm_joint_state": (
                    (1.0 - alpha) * curr_joints["left"] + alpha * target_joints["left"]
                ),
                "right_arm_joint_state": (
                    (1.0 - alpha) * curr_joints["right"]
                    + alpha * target_joints["right"]
                ),
                "left_ee_joint_state": np.array([target_grips["left"]]),
                "right_ee_joint_state": np.array([target_grips["right"]]),
            }
            sub_env.apply_action(cmd, action_type="joint")
            taken += 1
            if bool(env.is_success(env_idx=0)):
                success = True
                break

        self._remaining_budget = max(self._remaining_budget - taken, 0)
        done = success or self._remaining_budget <= 0
        post_obs = sub_env.get_native_obs()
        return StepOutcome(
            state=self._measure_state(post_obs),
            images=[] if done else self._extract_images(post_obs),
            reward=1.0 if success else 0.0,
            done=done,
            success=success,
            outcome="done" if success else ("budget" if done else "reached"),
            native_steps=taken,
        )

    def close(self) -> None:
        bridge = self._bridge
        self._bridge = None
        self._active_task = None
        if bridge is not None:
            try:
                bridge.close(clear_cache=True)
            except Exception:
                pass
