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

"""LIBERO simulator adapter for SFT data collection (Steps 1 & 2).

Supports two expert waypoint sources:
1. Standard LIBERO HDF5 demonstration files (``*_demo.hdf5``) when ``demo_dir``
   is provided: extracts dense ``robot0_base``-frame pose trajectories and
   segments them into macro-action keyframes.
2. Live privileged-state geometric planning from BDDL goal predicates + MuJoCo
   body/site/geom extents across ``libero_spatial``, ``libero_object``,
   ``libero_goal``, and ``libero_10`` when HDF5 demos are absent, and for
   dynamic closed-loop recovery planning after Step 2 perturbations.

All trajectories are verified closed-loop through
``rlinf.envs.sim.libero.vlm_controller.execute_action`` with the exact camera
orientation, state rounding, and mirrored instructions used by online RL.
"""

from __future__ import annotations

import copy
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.models.embodiment.qwen_vlm.protocol import (
    LIBERO_CAMERAS,
    LIBERO_ENVIRONMENT,
    LIBERO_SCHEMA,
    mirror_instruction,
    native_step_budget,
    reset_wait_steps,
)
from rlinf.utils.logging import get_logger
from toolkits.sim_sft_data.adapters.base import (
    BaseSimDataAdapter,
    EpisodeContext,
    StepOutcome,
    Waypoint,
)
from toolkits.sim_sft_data.keyframe import KeyframeConfig, segment_keyframes
from toolkits.sim_sft_data.perturbation import PerturbationEvent
from toolkits.sim_sft_data.schema import EpisodeSpec, SimSpec

logger = get_logger()

# Panda finger max span is 8.0 cm; wide bowls/plates require grasping the rim.
_BOWL_RIM_DEFAULT_RADIUS_CM = 4.6
_PLATE_RIM_DEFAULT_RADIUS_CM = 7.5
_MIN_GRASP_Z_CM = -3.0


def _make_state(
    x: float,
    y: float,
    z: float,
    roll: float,
    pitch: float,
    yaw: float,
    width: float,
) -> dict[str, dict[str, float]]:
    return {
        "arm": {
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
        },
        "gripper": {"width": float(width)},
    }


def _find_demo_file(demo_dir: Path | None, task_name: str) -> Path | None:
    if demo_dir is None or not demo_dir.is_dir():
        return None
    exact = demo_dir / f"{task_name}_demo.hdf5"
    if exact.is_file():
        return exact
    for candidate in sorted(demo_dir.rglob("*.hdf5")):
        if task_name in candidate.name:
            return candidate
    return None


class LiberoSimDataAdapter(BaseSimDataAdapter):
    """Full LIBERO data collection adapter using RLinf's VLM MotionController."""

    sim_spec = SimSpec(
        sim_name="libero",
        action_schema=LIBERO_SCHEMA,
        cameras=LIBERO_CAMERAS,
        environment_description=LIBERO_ENVIRONMENT,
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
        self._bddl_path: str | None = None
        self._parsed_bddl: dict[str, Any] | None = None
        self._remaining_budget: int = 0
        self._render_cache: dict[tuple[int, int, bool], Any] = {}
        self._neutral_rpy: tuple[float, float, float] = (3.14, 0.0, 0.0)
        self._reset_gripper_open = bool(
            self.extra_config.get("reset_gripper_open", True)
        )
        self._num_steps_wait = self.extra_config.get("num_steps_wait", None)

    def _noop_render(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        camera_name: str | None = None,
        depth: bool = False,
        mode: str = "offscreen",
        device_id: int = -1,
        segmentation: bool = False,
    ) -> Any:
        del camera_name, mode, device_id, segmentation
        h, w = height or 1, width or 1
        key = (h, w, depth)
        cached = self._render_cache.get(key)
        if cached is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            cached = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = cached
        return cached

    @contextmanager
    def _no_render(self):
        from rlinf.envs.sim.libero.vlm_controller import _robosuite_env

        sim = _robosuite_env(self._env).sim
        orig_render = sim.render
        sim.render = self._noop_render
        try:
            yield
        finally:
            sim.render = orig_render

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
        from rlinf.envs.sim.libero.libero_env import (
            _init_libero,
            _repoint_libero_config,
        )
        from rlinf.envs.sim.libero.utils import get_benchmark_overridden

        _init_libero()
        import libero.libero as l_base

        _repoint_libero_config(l_base)
        bench = get_benchmark_overridden(suite)()
        selected_tasks = (
            list(range(bench.n_tasks)) if task_ids is None else list(task_ids)
        )
        specs: list[EpisodeSpec] = []
        for task_id in selected_tasks:
            task = bench.get_task(task_id)
            demo_file = _find_demo_file(demo_dir, task.name)
            if demo_file is not None:
                import h5py

                with h5py.File(demo_file, "r") as hf:
                    demo_keys = sorted(
                        hf["data"].keys(),
                        key=lambda k: int(k.split("_")[-1])
                        if k.split("_")[-1].isdigit()
                        else k,
                    )
                for trial_idx, demo_key in enumerate(demo_keys[:max_trials_per_task]):
                    specs.append(
                        EpisodeSpec(
                            sim_name="libero",
                            suite=suite,
                            task_id=task_id,
                            trial_id=trial_idx,
                            task_name=task.name,
                            seed=seed + task_id * 1000 + trial_idx,
                            demo_path=str(demo_file),
                            demo_key=demo_key,
                        )
                    )
            else:
                init_states = bench.get_task_init_states(task_id)
                n_trials = min(int(max_trials_per_task), len(init_states))
                for trial_id in range(n_trials):
                    specs.append(
                        EpisodeSpec(
                            sim_name="libero",
                            suite=suite,
                            task_id=task_id,
                            trial_id=trial_id,
                            task_name=task.name,
                            seed=seed + task_id * 1000 + trial_id,
                        )
                    )
        return specs

    def _capture_images(self) -> list[np.ndarray]:
        from rlinf.envs.sim.libero.utils import (
            get_libero_image,
            get_libero_wrist_image,
        )
        from rlinf.envs.sim.libero.vlm_controller import _robosuite_env

        raw_obs = _robosuite_env(self._env)._get_observations(force_update=True)
        return [
            get_libero_image(raw_obs).copy(),
            get_libero_wrist_image(raw_obs).copy(),
        ]

    def _settle_after_reset(self) -> None:
        wait_steps = reset_wait_steps(True, self._num_steps_wait)
        zero_action = np.zeros(7, dtype=np.float64)
        if self._reset_gripper_open:
            zero_action[-1] = -1.0
        with self._no_render():
            for _ in range(wait_steps):
                self._env.step(zero_action)

    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        from rlinf.envs.sim.libero.libero_env import (
            _init_libero,
            _repoint_libero_config,
        )
        from rlinf.envs.sim.libero.utils import get_benchmark_overridden
        from rlinf.envs.sim.libero.vlm_controller import observe_state

        self.close()
        _init_libero()
        import libero.libero as l_base
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.envs.bddl_utils import robosuite_parse_problem

        _repoint_libero_config(l_base)
        bddl_root = l_base.get_libero_path("bddl_files")
        bench = get_benchmark_overridden(spec.suite)()
        task = bench.get_task(spec.task_id)
        bddl_path = os.path.join(bddl_root, task.problem_folder, task.bddl_file)
        self._bddl_path = bddl_path
        self._parsed_bddl = robosuite_parse_problem(bddl_path)

        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=self.camera_height,
            camera_widths=self.camera_width,
            hard_reset=False,
        )
        self._env.seed(spec.seed)
        self._env.reset()

        source_type = "privileged_planner"
        if spec.demo_path and spec.demo_key:
            import h5py

            with h5py.File(spec.demo_path, "r") as hf:
                init_state = hf["data"][spec.demo_key]["states"][0]
            self._env.set_init_state(init_state)
            source_type = "hdf5_demo"
        else:
            init_states = bench.get_task_init_states(spec.task_id)
            self._env.set_init_state(init_states[spec.trial_id])

        self._settle_after_reset()
        init_state_dict = observe_state(self._env)
        arm = init_state_dict["arm"]
        self._neutral_rpy = (arm["roll"], arm["pitch"], arm["yaw"])
        init_images = self._capture_images()

        source_suite = str(spec.extra.get("source_suite", spec.suite))
        self._remaining_budget = native_step_budget(source_suite)
        instruction = mirror_instruction(str(task.language))
        return EpisodeContext(
            spec=spec,
            instruction=instruction,
            source_type=source_type,
            initial_state=init_state_dict,
            initial_images=init_images,
            extra={
                "bddl_path": bddl_path,
                "goal_state": list(self._parsed_bddl.get("goal_state", [])),
                "native_budget": self._remaining_budget,
            },
        )

    def _extract_hdf5_waypoints(
        self,
        spec: EpisodeSpec,
        keyframe_cfg: KeyframeConfig,
    ) -> list[Waypoint]:
        import h5py

        from rlinf.envs.sim.libero.vlm_controller import (
            _robosuite_env,
            _round_state,
            measure_quantities,
        )

        assert spec.demo_path is not None and spec.demo_key is not None
        scene = _robosuite_env(self._env)
        with h5py.File(spec.demo_path, "r") as hf:
            demo_states = np.asarray(hf["data"][spec.demo_key]["states"])

        dense_states: list[dict[str, dict[str, float]]] = []
        with self._no_render():
            for flat_state in demo_states:
                scene.sim.set_state_from_flattened(flat_state)
                scene.sim.forward()
                obs = scene._get_observations()
                dense_states.append(_round_state(measure_quantities(scene, obs)))

            # Restore clean initial state + settle before live closed-loop replay.
            self._env.reset()
            self._env.set_init_state(demo_states[0])
        self._settle_after_reset()

        kf_indices = segment_keyframes(dense_states, LIBERO_SCHEMA, keyframe_cfg)
        waypoints: list[Waypoint] = []
        prev_width = dense_states[0]["gripper"]["width"]
        for kf_idx in kf_indices:
            st = dense_states[kf_idx]
            width = st["gripper"]["width"]
            tag = "hdf5_move"
            explicit_grip = None
            if width - prev_width <= -keyframe_cfg.gripper_change_cm:
                tag = "grasp"
                explicit_grip = {"gripper": -8.0}
            elif width - prev_width >= keyframe_cfg.gripper_change_cm:
                tag = "release"
                explicit_grip = {"gripper": 8.0}
            waypoints.append(
                Waypoint(
                    target_state=st,
                    phase_tag=tag,
                    explicit_gripper_delta=explicit_grip,
                )
            )
            prev_width = width
        return waypoints

    def _base_transform(self) -> tuple[np.ndarray, np.ndarray]:
        from rlinf.envs.sim.libero.vlm_controller import _base, _robosuite_env

        scene = _robosuite_env(self._env)
        return _base(scene)

    def _object_geometry_base_cm(self, obj_name: str) -> dict[str, float] | None:
        """Read an object or BDDL region center and extents in ``robot0_base`` cm."""
        from rlinf.envs.sim.libero.vlm_controller import _robosuite_env

        scene = _robosuite_env(self._env)
        sim = scene.sim
        base_pos, base_rot = self._base_transform()

        # 1. Prefer LIBERO's object_states_dict (covers both objects and BDDL regions).
        center_cm: np.ndarray | None = None
        half_extents_cm = np.array([2.0, 2.0, 2.0], dtype=np.float64)
        obj_state = getattr(scene, "object_states_dict", {}).get(obj_name)
        if obj_state is not None:
            try:
                gs = obj_state.get_geom_state()
                center_cm = base_rot.T @ (np.asarray(gs["pos"]) - base_pos) * 100.0
            except Exception:
                center_cm = None

        # Check matching MuJoCo site for region extents (e.g. basket_1_contain_region).
        try:
            site_id = sim.model.site_name2id(obj_name)
            site_world = sim.data.site_xpos[site_id].copy()
            if center_cm is None:
                center_cm = base_rot.T @ (site_world - base_pos) * 100.0
            site_size = (
                np.asarray(sim.model.site_size[site_id], dtype=np.float64) * 100.0
            )
            half_extents_cm = np.maximum(site_size, np.array([0.5, 0.5, 0.5]))
        except ValueError:
            site_id = None

        # 2. Look up MuJoCo body for precise object geom bounds.
        body_id = None
        for cname in (f"{obj_name}_main", obj_name):
            try:
                body_id = sim.model.body_name2id(cname)
                break
            except ValueError:
                continue

        if body_id is not None:
            world_pos = sim.data.body_xpos[body_id].copy()
            body_cm = base_rot.T @ (world_pos - base_pos) * 100.0
            if center_cm is None:
                center_cm = body_cm
            geom_ids = [
                gid
                for gid in range(sim.model.ngeom)
                if sim.model.geom_bodyid[gid] == body_id
            ]
            if geom_ids:
                xs, ys, zs = [body_cm[0]], [body_cm[1]], [body_cm[2]]
                for gid in geom_ids:
                    g_pos_cm = base_rot.T @ (sim.data.geom_xpos[gid] - base_pos) * 100.0
                    g_mat_base = base_rot.T @ sim.data.geom_xmat[gid].reshape(3, 3)
                    g_size_cm = sim.model.geom_size[gid] * 100.0
                    # Axis-aligned projection of oriented geom extents.
                    sx = float(g_size_cm[0])
                    sy = float(g_size_cm[1] if g_size_cm[1] > 0 else sx)
                    sz = float(g_size_cm[2] if g_size_cm[2] > 0 else sx)
                    ext = np.abs(g_mat_base) @ np.array([sx, sy, sz], dtype=np.float64)
                    xs.extend([g_pos_cm[0] - ext[0], g_pos_cm[0] + ext[0]])
                    ys.extend([g_pos_cm[1] - ext[1], g_pos_cm[1] + ext[1]])
                    zs.extend([g_pos_cm[2] - ext[2], g_pos_cm[2] + ext[2]])
                return {
                    "x": float(center_cm[0]),
                    "y": float(center_cm[1]),
                    "z": float(center_cm[2]),
                    "x_min": float(min(xs)),
                    "x_max": float(max(xs)),
                    "y_min": float(min(ys)),
                    "y_max": float(max(ys)),
                    "z_min": float(min(zs)),
                    "z_max": float(max(zs)),
                    "x_span": float(max(xs) - min(xs)),
                    "y_span": float(max(ys) - min(ys)),
                    "z_span": float(max(zs) - min(zs)),
                    "is_region": 0.0,
                }

        if center_cm is None:
            return None

        hx, hy, hz = [float(v) for v in half_extents_cm]
        return {
            "x": float(center_cm[0]),
            "y": float(center_cm[1]),
            "z": float(center_cm[2]),
            "x_min": float(center_cm[0] - hx),
            "x_max": float(center_cm[0] + hx),
            "y_min": float(center_cm[1] - hy),
            "y_max": float(center_cm[1] + hy),
            "z_min": float(center_cm[2] - hz),
            "z_max": float(center_cm[2] + hz),
            "x_span": 2.0 * hx,
            "y_span": 2.0 * hy,
            "z_span": 2.0 * hz,
            "is_region": 1.0,
        }

    def _compute_grasp_pose(
        self, obj_name: str, geom: dict[str, float]
    ) -> tuple[float, float, float, float]:
        """Return ``(dx_cm, dy_cm, grasp_z_cm, yaw_offset_rad)`` for ``obj_name``."""
        lower = obj_name.lower()
        # 1. Hollow wide containers (bowls, ramekins, plates): pinch the rim.
        if "bowl" in lower or "ramekin" in lower:
            radius_cm = _BOWL_RIM_DEFAULT_RADIUS_CM
            dy = -radius_cm if geom["y"] >= 0.0 else radius_cm
            grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 1.8)
            return 0.0, dy, grasp_z, 0.0

        if "plate" in lower:
            radius_cm = _PLATE_RIM_DEFAULT_RADIUS_CM
            dy = -radius_cm if geom["y"] >= 0.0 else radius_cm
            grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 0.5)
            return 0.0, dy, grasp_z, 0.0

        # 2. Tall bottles / cartons / cans / mugs: grasp near upper-mid body.
        if "wine_bottle" in lower:
            grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 10.0)
            return 0.0, 0.0, grasp_z, 0.0

        if "mug" in lower or "moka_pot" in lower:
            grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 3.5)
            return 0.0, 0.0, grasp_z, 0.0

        if any(
            k in lower
            for k in (
                "milk",
                "orange_juice",
                "ketchup",
                "bbq_sauce",
                "salad_dressing",
            )
        ):
            grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 5.5)
            yaw_off = math.pi / 2.0 if geom["y_span"] > geom["x_span"] + 1.5 else 0.0
            return 0.0, 0.0, grasp_z, yaw_off

        if any(k in lower for k in ("alphabet_soup", "tomato_sauce")):
            grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 3.0)
            return 0.0, 0.0, grasp_z, 0.0

        # 3. Rectangular boxes / books (butter, cream_cheese, chocolate_pudding, book):
        # align Panda fingers (which close along Y at yaw=0) across the narrow axis.
        yaw_off = math.pi / 2.0 if geom["y_span"] > geom["x_span"] + 1.0 else 0.0
        grasp_z = max(_MIN_GRASP_Z_CM, geom["z"] + 1.2)
        return 0.0, 0.0, grasp_z, yaw_off

    def _plan_pick_place_waypoints(
        self,
        src_obj: str,
        dst_obj: str,
        *,
        already_grasped: bool = False,
        current_state: dict[str, dict[str, float]] | None = None,
        place_xy_offset: tuple[float, float] = (0.0, 0.0),
    ) -> list[Waypoint]:
        src_geom = self._object_geometry_base_cm(src_obj)
        dst_geom = self._object_geometry_base_cm(dst_obj)
        if src_geom is None or dst_geom is None:
            raise RuntimeError(
                f"LIBERO planner could not locate MuJoCo bodies/sites for goal "
                f"({src_obj!r} -> {dst_obj!r})."
            )

        roll, pitch, base_yaw = self._neutral_rpy
        dx_grasp, dy_grasp, z_grasp, yaw_off = self._compute_grasp_pose(
            src_obj, src_geom
        )
        grasp_yaw = base_yaw + yaw_off
        gx = src_geom["x"] + dx_grasp
        gy = src_geom["y"] + dy_grasp

        # Safe vertical clearance above both source and destination while staying
        # inside Panda's kinematic reach ceiling.
        src_top = max(src_geom["z"] + 4.0, z_grasp + 3.0)
        dst_top = (
            dst_geom["z_max"] + 2.0
            if dst_geom["is_region"] > 0.5
            else dst_geom["z"] + 4.0
        )
        z_approach = min(max(src_top + 9.0, z_grasp + 11.0), 33.0)
        z_lift = min(max(src_top + 11.0, dst_top + 12.0), 35.0)

        # Compensate rim offset + optional multi-object slot offset on destination.
        px = dst_geom["x"] + dx_grasp + place_xy_offset[0]
        py = dst_geom["y"] + dy_grasp + place_xy_offset[1]
        if "contain_region" in dst_obj.lower():
            z_place = min(dst_geom["z_max"] + 3.0, z_lift - 2.0)
        elif "wine_bottle" in src_obj.lower():
            z_place = dst_geom["z"] + 11.0
        elif any(
            k in src_obj.lower()
            for k in ("milk", "orange_juice", "ketchup", "bbq_sauce", "salad_dressing")
        ):
            z_place = dst_geom["z"] + 7.5
        else:
            z_place = dst_geom["z"] + 5.0

        waypoints: list[Waypoint] = []
        if not already_grasped:
            waypoints.append(
                Waypoint(
                    target_state=_make_state(
                        gx, gy, z_approach, roll, pitch, grasp_yaw, 8.0
                    ),
                    phase_tag="approach_obj",
                )
            )
            waypoints.append(
                Waypoint(
                    target_state=_make_state(
                        gx, gy, z_grasp, roll, pitch, grasp_yaw, 8.0
                    ),
                    phase_tag="pre_grasp",
                )
            )
            waypoints.append(
                Waypoint(
                    target_state=_make_state(
                        gx, gy, z_grasp, roll, pitch, grasp_yaw, 0.0
                    ),
                    phase_tag="grasp",
                    explicit_gripper_delta={"gripper": -8.0},
                )
            )
            waypoints.append(
                Waypoint(
                    target_state=_make_state(
                        gx, gy, z_lift, roll, pitch, grasp_yaw, 0.0
                    ),
                    phase_tag="lift",
                )
            )
        elif current_state is not None:
            curr_arm = current_state["arm"]
            if curr_arm["z"] < z_lift - 2.0:
                waypoints.append(
                    Waypoint(
                        target_state=_make_state(
                            curr_arm["x"],
                            curr_arm["y"],
                            z_lift,
                            roll,
                            pitch,
                            grasp_yaw,
                            0.0,
                        ),
                        phase_tag="recovery_lift",
                    )
                )

        waypoints.append(
            Waypoint(
                target_state=_make_state(px, py, z_lift, roll, pitch, grasp_yaw, 0.0),
                phase_tag="transit",
            )
        )
        waypoints.append(
            Waypoint(
                target_state=_make_state(px, py, z_place, roll, pitch, grasp_yaw, 0.0),
                phase_tag="pre_place",
            )
        )
        waypoints.append(
            Waypoint(
                target_state=_make_state(px, py, z_place, roll, pitch, grasp_yaw, 8.0),
                phase_tag="release",
                explicit_gripper_delta={"gripper": 8.0},
            )
        )
        waypoints.append(
            Waypoint(
                target_state=_make_state(px, py, z_lift, roll, pitch, grasp_yaw, 8.0),
                phase_tag="retreat",
            )
        )
        return waypoints

    def _plan_turnon_stove_waypoints(self, stove_name: str) -> list[Waypoint]:
        """Plan macro waypoints to push/turn the flat stove power switch."""
        from rlinf.envs.sim.libero.vlm_controller import _robosuite_env

        scene = _robosuite_env(self._env)
        sim = scene.sim
        base_pos, base_rot = self._base_transform()
        button_cm = None
        for bid in range(sim.model.nbody):
            bname = sim.model.body_id2name(bid) or ""
            if stove_name in bname and ("button" in bname or "knob" in bname):
                button_cm = base_rot.T @ (sim.data.body_xpos[bid] - base_pos) * 100.0
                break
        if button_cm is None:
            geom = self._object_geometry_base_cm(stove_name)
            if geom is None:
                raise RuntimeError(f"Could not locate stove {stove_name!r}")
            button_cm = np.array([geom["x"], geom["y"], geom["z"] + 2.0])

        roll, pitch, yaw = self._neutral_rpy
        bx, by, bz = [float(v) for v in button_cm]
        return [
            Waypoint(
                target_state=_make_state(
                    bx, by - 4.0, bz + 10.0, roll, pitch, yaw, 0.0
                ),
                phase_tag="approach_obj",
                explicit_gripper_delta={"gripper": -8.0},
            ),
            Waypoint(
                target_state=_make_state(bx, by - 4.0, bz + 0.5, roll, pitch, yaw, 0.0),
                phase_tag="pre_grasp",
            ),
            Waypoint(
                target_state=_make_state(bx, by + 5.0, bz + 0.5, roll, pitch, yaw, 0.0),
                phase_tag="push_switch",
            ),
            Waypoint(
                target_state=_make_state(
                    bx, by + 5.0, bz + 12.0, roll, pitch, yaw, 8.0
                ),
                phase_tag="retreat",
                explicit_gripper_delta={"gripper": 8.0},
            ),
        ]

    def _parse_goals(self) -> list[tuple[str, ...]]:
        if not self._parsed_bddl:
            return []
        goals: list[tuple[str, ...]] = []
        for pred in self._parsed_bddl.get("goal_state", []):
            if not isinstance(pred, (list, tuple)) or len(pred) < 2:
                continue
            goals.append(tuple(str(x) for x in pred))
        return goals

    def plan_waypoints(
        self,
        ctx: EpisodeContext,
        keyframe_cfg: KeyframeConfig,
    ) -> list[Waypoint]:
        if ctx.spec.demo_path and ctx.spec.demo_key:
            return self._extract_hdf5_waypoints(ctx.spec, keyframe_cfg)

        goals = self._parse_goals()
        if not goals:
            raise NotImplementedError(
                f"Task {ctx.spec.task_name!r} has empty BDDL goals; "
                "supply --demo-dir with LIBERO HDF5 demonstrations."
            )

        # Count how many goals target the same container so multi-item drops spread out.
        dst_counts: dict[str, int] = {}
        for pred in goals:
            if pred[0].lower() in ("on", "in") and len(pred) >= 3:
                dst_counts[pred[2]] = dst_counts.get(pred[2], 0) + 1
        dst_seen: dict[str, int] = {}

        all_waypoints: list[Waypoint] = []
        # Execute turnon before pick-place if both appear so objects don't block the knob.
        ordered = sorted(goals, key=lambda g: 0 if g[0].lower() == "turnon" else 1)
        for pred in ordered:
            verb = pred[0].lower()
            if verb in ("on", "in") and len(pred) >= 3:
                src_obj, dst_obj = pred[1], pred[2]
                slot = dst_seen.get(dst_obj, 0)
                dst_seen[dst_obj] = slot + 1
                xy_off = (0.0, 0.0)
                if dst_counts.get(dst_obj, 1) >= 2:
                    xy_off = (0.0, -3.5 if slot == 0 else 3.5)
                all_waypoints.extend(
                    self._plan_pick_place_waypoints(
                        src_obj, dst_obj, place_xy_offset=xy_off
                    )
                )
            elif verb == "turnon" and len(pred) >= 2:
                all_waypoints.extend(self._plan_turnon_stove_waypoints(pred[1]))
            else:
                raise NotImplementedError(
                    f"Task {ctx.spec.task_name!r} contains predicate {pred!r} "
                    "not yet handled by the geometric planner; supply --demo-dir "
                    "with LIBERO HDF5 demonstrations for this task."
                )
        return all_waypoints

    def plan_recovery_waypoints(
        self,
        ctx: EpisodeContext,
        current_state: dict[str, dict[str, float]],
        remaining_waypoints: list[Waypoint],
        event: PerturbationEvent,
    ) -> list[Waypoint]:
        """Re-plan live from MuJoCo object poses after a perturbation."""
        goals = self._parse_goals()
        if (
            len(goals) == 1
            and goals[0][0].lower() in ("on", "in")
            and len(goals[0]) >= 3
            and ctx.source_type == "privileged_planner"
        ):
            src_obj, dst_obj = goals[0][1], goals[0][2]
            recovered: list[Waypoint] = []
            pre_grasp_phases = {"approach_obj", "pre_grasp", "grasp"}
            was_before_grasp = event.phase_tag in pre_grasp_phases
            if was_before_grasp:
                if (
                    event.mode == "premature_close"
                    or current_state["gripper"]["width"] < 5.0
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
                fresh = self._plan_pick_place_waypoints(
                    src_obj, dst_obj, already_grasped=False
                )
                if fresh:
                    fresh[0].phase_tag = "recovery_realign"
                recovered.extend(fresh)
                return recovered

            src_geom = self._object_geometry_base_cm(src_obj)
            arm = current_state["arm"]
            dist_to_obj = (
                float(
                    np.linalg.norm(
                        np.array([arm["x"], arm["y"], arm["z"]])
                        - np.array([src_geom["x"], src_geom["y"], src_geom["z"]])
                    )
                )
                if src_geom is not None
                else 999.0
            )
            still_holding = (
                current_state["gripper"]["width"] < 6.5 and dist_to_obj < 12.0
            )
            if not still_holding and current_state["gripper"]["width"] < 5.0:
                open_st = copy.deepcopy(current_state)
                open_st["gripper"]["width"] = 8.0
                recovered.append(
                    Waypoint(
                        target_state=open_st,
                        phase_tag="recovery_open",
                        explicit_gripper_delta={"gripper": 8.0},
                    )
                )
            fresh = self._plan_pick_place_waypoints(
                src_obj,
                dst_obj,
                already_grasped=still_holding,
                current_state=current_state,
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
        from rlinf.envs.sim.libero.vlm_controller import execute_action

        with self._no_render():
            res = execute_action(
                self._env,
                action,
                native_budget=self._remaining_budget,
            )
        native_steps = int(res["native_steps"])
        self._remaining_budget = max(self._remaining_budget - native_steps, 0)
        done = bool(res["done"]) or self._remaining_budget <= 0
        images = [] if done else self._capture_images()
        return StepOutcome(
            state=res["state"],
            images=images,
            reward=float(res["reward"]),
            done=done,
            success=bool(res["success"]),
            outcome=str(res["outcome"]),
            native_steps=native_steps,
        )

    def close(self) -> None:
        env = self._env
        self._env = None
        self._parsed_bddl = None
        self._render_cache.clear()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
