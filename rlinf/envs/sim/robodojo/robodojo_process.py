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

"""Ray actors and runtime helpers for RoboDojo cohort simulator processes."""

from __future__ import annotations

import base64
import errno
import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import ray
import yaml
from omegaconf import DictConfig, OmegaConf

from rlinf.agents.embodied.protocol import ROBODOJO_CAMERAS, draw_coord_ruler
from rlinf.envs.sim.robodojo.vlm_tools import (
    DEFAULT_MAX_GRIPPER_WIDTH_CM,
    ROBODOJO_CAMERA_TO_NATIVE,
    ROBODOJO_IMAGE_KEYS,
    build_robodojo_feedback,
    crop_robodojo_zoom,
    project_robodojo_pixel_to_3d,
    translate_tool_cmd_to_macro_action,
)

logger = logging.getLogger(__name__)

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "RoboDojoCohortProcess",
    "build_robodojo_runtime_env_vars",
    "build_robodojo_task_config",
    "create_curobo_configs",
    "encode_rgb_to_png_b64",
    "is_unstable_scene",
]


def encode_rgb_to_png_b64(image: Any, *, compress_level: int = 1) -> str:
    """Losslessly encode an HxWx3 uint8 RGB array (or PIL Image) to base64 PNG."""
    from PIL import Image

    if isinstance(image, Image.Image):
        pil_img = image if image.mode == "RGB" else image.convert("RGB")
    else:
        arr = np.asarray(image)
        pil_img = Image.fromarray(arr)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=compress_level)
    return base64.b64encode(buf.getvalue()).decode("ascii")


UNSTABLE_RESET_ATTEMPTS = 8

_PASSTHROUGH_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "PYTHONPATH",
    "ROBODOJO_ASSETS_ROOT",
    "ROBODOJO_SOURCE_ROOT",
    "ROBODOJO_ROOT",
    "OMNI_KIT_ACCEPT_EULA",
    "ISAAC_PATH",
    "EXP_PATH",
    "CARB_APP_PATH",
)


def is_unstable_scene(exc: BaseException) -> bool:
    """Return whether a bridge error is RoboDojo's layout settle failure."""
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def _curobo_config_resolves(config: Path) -> bool:
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def create_curobo_configs(assets_path: str) -> None:
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``.

    Skips unrelated directories without a cuRobo config/template, uses atomic
    ``os.replace`` (compatible with NFS/Lustre/FUSE), and tolerates read-only
    asset mounts when ``curobo.yml`` already exists because
    ``RLinf/RoboDojo@dev/cohort-runtime`` resolves ``${ASSETS_PATH}`` in memory.
    """
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot in sorted(robots_dir.iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        template = robot / "curobo_tmp.yml"
        if not config.is_file() and not template.is_file():
            continue
        if config.is_file() and _curobo_config_resolves(config):
            continue
        if not template.is_file():
            if config.is_file():
                logger.warning(
                    "RoboDojo robot %s has curobo.yml with unresolved paths and no "
                    "curobo_tmp.yml template; relying on runtime path resolution.",
                    robot,
                )
                continue
            raise FileNotFoundError(
                f"{robot} has no usable curobo.yml and no curobo_tmp.yml "
                "template; the RoboDojo runtime cannot build its motion planner."
            )
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(content)
            os.replace(temporary, config)
        except OSError as exc:
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError:
                pass
            if config.is_file() and exc.errno in (
                errno.EROFS,
                errno.EACCES,
                errno.EPERM,
            ):
                logger.warning(
                    "Cannot rewrite %s on read-only mount (%s); relying on runtime "
                    "in-memory asset path resolution.",
                    config,
                    exc,
                )
                continue
            raise


def build_robodojo_runtime_env_vars(
    assets_path: str | None = None,
    *,
    cuda_visible_devices: str | None = None,
    cuda_mps_pipe_dir: str | None = None,
    pythonpath: str | None = None,
    source_root: str | None = None,
) -> dict[str, str]:
    """Build ``runtime_env['env_vars']`` for a RoboDojo Ray cohort actor."""
    env_vars = {
        key: os.environ[key] for key in _PASSTHROUGH_ENV_VARS if key in os.environ
    }
    if assets_path is not None:
        env_vars["ROBODOJO_ASSETS_ROOT"] = str(assets_path)
    if source_root is not None:
        env_vars["ROBODOJO_SOURCE_ROOT"] = str(source_root)
    if cuda_visible_devices is not None:
        env_vars["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if cuda_mps_pipe_dir is not None:
        env_vars["CUDA_MPS_PIPE_DIRECTORY"] = str(cuda_mps_pipe_dir)
    if pythonpath is not None:
        env_vars["PYTHONPATH"] = str(pythonpath)
    env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
    return env_vars


def build_robodojo_task_config(
    task_config: dict | DictConfig,
    *,
    enable_depth_tools: bool = True,
) -> dict[str, Any]:
    """Return a plain task_config dict aligned with depth-tool & lazy-planner settings."""
    resolved = (
        OmegaConf.to_container(task_config, resolve=True)
        if isinstance(task_config, DictConfig)
        else dict(task_config)
    )
    depth_default = bool(enable_depth_tools)
    resolved.setdefault("include_depth", depth_default)
    resolved.setdefault("include_camera_calibration", depth_default)
    resolved.setdefault("include_vision_dict", depth_default)
    resolved.setdefault("lazy_planner", True)
    return resolved


@ray.remote(
    num_cpus=0, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoCohortProcess:
    """Own one in-process RoboDojo ``CohortEnv`` on a synchronous Ray actor's main thread.

    Handles unified VLM JSON tool-call translation (``move_to``, ``move_delta``,
    ``set_gripper``), actor-local RGB-D sensor caching for zero-step
    ``pixel_to_3d`` / ``zoom_crop`` queries, optional 0..1000 coordinate ruler
    overlays, structured proprioceptive feedback, and parallel PNG encoding.
    """

    def __init__(
        self,
        task_config: dict,
        num_envs: int,
        env_seeds: list[int] | None = None,
        *,
        enable_depth_tools: bool = True,
        overlay_coord_ruler: bool = True,
        png_compress_level: int = 1,
    ):
        from robodojo_runtime.bridge import CohortEnv

        self._num_envs = int(num_envs)
        self._task_config = dict(task_config)
        self._enable_depth_tools = bool(enable_depth_tools)
        self._overlay_coord_ruler = bool(overlay_coord_ruler)
        self._png_compress_level = int(png_compress_level)

        self.cohort = CohortEnv(
            task_config=self._task_config,
            num_envs=self._num_envs,
            env_seeds=env_seeds,
            in_process=True,
        )
        self._png_executor = ThreadPoolExecutor(
            max_workers=min(8, max(2, self._num_envs)),
            thread_name_prefix="cohort-png",
        )
        self._init_slot_tracking()

    def _init_slot_tracking(self) -> None:
        n = self._num_envs
        self._step_limit = int(self._task_config.get("max_episode_steps") or 400)
        self._max_gripper_width_cm = DEFAULT_MAX_GRIPPER_WIDTH_CM
        self._slot_states: list[dict[str, dict[str, float]] | None] = [None] * n
        self._slot_gripper_cmds: list[dict[str, str]] = [
            {"left": "open", "right": "open"} for _ in range(n)
        ]
        self._slot_remaining_budget: list[int] = [self._step_limit] * n
        self._slot_done: list[bool] = [False] * n
        self._slot_cameras: list[tuple[str, ...]] = [ROBODOJO_CAMERAS] * n
        self._slot_rgb: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._slot_depth: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._slot_K: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._slot_T: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        self._env_origins: np.ndarray = np.zeros((n, 3), dtype=np.float64)

    def _sync_runtime_metadata(self) -> None:
        native = getattr(self.cohort, "_backend", None)
        if native is None:
            return
        controller = getattr(native, "_macro_controller", None)
        if controller is not None:
            step_lim = getattr(controller, "step_limit", None)
            if step_lim is not None and int(step_lim) > 0:
                self._step_limit = int(step_lim)
            robots = getattr(controller, "robots", None) or {}
            for robot in robots.values():
                scale = getattr(robot, "gripper_scale", None)
                if scale is not None and len(scale) >= 2:
                    span_cm = 100.0 * 2.0 * abs(float(scale[1]) - float(scale[0]))
                    if span_cm > 1.0:
                        self._max_gripper_width_cm = span_cm
                        break
        env = getattr(native, "env", None)
        found_origins = False
        if env is not None:
            for candidate in (
                getattr(getattr(env, "scene_manager", None), "env_origins", None),
                getattr(
                    getattr(getattr(env, "robot_manager", None), "scene", None),
                    "env_origins",
                    None,
                ),
                getattr(
                    getattr(getattr(env, "sim", None), "scene", None),
                    "env_origins",
                    None,
                ),
                getattr(env, "env_origins", None),
                getattr(getattr(env, "scene", None), "env_origins", None),
            ):
                if candidate is None:
                    continue
                try:
                    if hasattr(candidate, "detach"):
                        arr = np.asarray(
                            candidate.detach().cpu().numpy(), dtype=np.float64
                        )
                    else:
                        arr = np.asarray(candidate, dtype=np.float64)
                except (TypeError, ValueError):
                    continue
                if (
                    arr.ndim >= 2
                    and arr.shape[0] >= self._num_envs
                    and arr.shape[1] >= 3
                ):
                    self._env_origins = arr[: self._num_envs, :3].copy()
                    found_origins = True
                    break
        if not found_origins and self._num_envs > 1:
            logger.warning(
                "Could not locate env_origins on RoboDojo env (num_envs=%d); "
                "pixel_to_3d may be offset on slots > 0.",
                self._num_envs,
            )

    def _read_exact_quantities(self) -> list[dict[str, dict[str, float]] | None]:
        """Read unrounded exact robot quantities from BatchMotionController if available."""
        native = getattr(self.cohort, "_backend", None)
        controller = (
            getattr(native, "_macro_controller", None) if native is not None else None
        )
        if controller is not None and hasattr(controller, "_read_state_batch_checked"):
            try:
                poses, fingers, nonfinite = controller._read_state_batch_checked(
                    list(range(self._num_envs))
                )
                out: list[dict[str, dict[str, float]] | None] = []
                for i in range(self._num_envs):
                    if i in nonfinite:
                        out.append(self._slot_states[i])
                    else:
                        out.append(
                            controller.quantities(
                                {arm: poses[arm][i] for arm in controller.ARMS},
                                {
                                    arm: [float(x) for x in fingers[arm][i]]
                                    for arm in controller.ARMS
                                },
                            )
                        )
                return out
            except Exception:
                pass
        return list(self._slot_states)

    def _capture_sensor_cache(self, results: list[dict[str, Any]]) -> None:
        """Cache clean RGB frames and depth/calibration per live slot inside this actor."""
        native = getattr(self.cohort, "_backend", None)
        obs_batch = (
            getattr(native, "_last_obs_batch", None) if native is not None else None
        )
        for slot_idx, item in enumerate(results):
            imgs = item.get("images")
            if not imgs or item.get("done"):
                continue
            obs = (
                obs_batch[slot_idx]
                if obs_batch is not None and slot_idx < len(obs_batch)
                else None
            )
            rgb_map: dict[str, np.ndarray] = {}
            cam_order: list[str] = []
            if isinstance(obs, dict):
                for img_key, alias in ROBODOJO_IMAGE_KEYS:
                    if obs.get(img_key) is not None:
                        rgb_map[alias] = np.ascontiguousarray(
                            obs[img_key], dtype=np.uint8
                        )
                        cam_order.append(alias)
            if len(cam_order) != len(imgs):
                cam_order = list(ROBODOJO_CAMERAS[: len(imgs)])
                rgb_map = {
                    alias: np.ascontiguousarray(img, dtype=np.uint8)
                    for alias, img in zip(cam_order, imgs)
                }
            self._slot_cameras[slot_idx] = tuple(cam_order)
            self._slot_rgb[slot_idx] = rgb_map

            if self._enable_depth_tools and isinstance(obs, dict):
                vision = obs.get("vision") or {}
                depth_map: dict[str, np.ndarray] = {}
                k_map: dict[str, np.ndarray] = {}
                t_map: dict[str, np.ndarray] = {}
                for alias in cam_order:
                    native_cam = ROBODOJO_CAMERA_TO_NATIVE.get(alias)
                    cam_data = vision.get(native_cam) if native_cam else None
                    if not isinstance(cam_data, dict):
                        continue
                    depth = cam_data.get("depth")
                    k_mat = cam_data.get("intrinsic_matrix")
                    t_mat = cam_data.get("extrinsic_matrix")
                    if depth is not None and k_mat is not None and t_mat is not None:
                        depth_map[alias] = np.asarray(depth, dtype=np.float64)
                        k_map[alias] = np.asarray(k_mat, dtype=np.float64)
                        t_map[alias] = np.asarray(t_mat, dtype=np.float64)
                self._slot_depth[slot_idx] = depth_map
                self._slot_K[slot_idx] = k_map
                self._slot_T[slot_idx] = t_map

    def _encode_results_in_actor(
        self,
        results: list[dict[str, Any]],
        compress_level: int,
        *,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        use_ruler = (
            self._overlay_coord_ruler
            if overlay_coord_ruler is None
            else bool(overlay_coord_ruler)
        )
        tasks: list[tuple[int, int, Any]] = []
        for slot_idx, item in enumerate(results):
            imgs = item.get("images")
            if imgs:
                for img_idx, img in enumerate(imgs):
                    tasks.append((slot_idx, img_idx, img))

        def _render_and_encode(img: Any) -> str:
            frame = draw_coord_ruler(img) if use_ruler else img
            return encode_rgb_to_png_b64(frame, compress_level=compress_level)

        encoded_map: dict[tuple[int, int], str] = {}
        if tasks:
            futs = [
                (s_i, im_i, self._png_executor.submit(_render_and_encode, img))
                for s_i, im_i, img in tasks
            ]
            for s_i, im_i, fut in futs:
                encoded_map[(s_i, im_i)] = fut.result()
        encode_s = time.perf_counter() - t0
        for slot_idx, item in enumerate(results):
            imgs = item.pop("images", None)
            if imgs:
                item["image_data"] = [
                    encoded_map[(slot_idx, im_i)] for im_i in range(len(imgs))
                ]
            else:
                item["image_data"] = None
            timing = dict(item.get("timing") or {})
            timing["encode_s"] = encode_s
            item["timing"] = timing
        return results

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Check saved-layout readability against the native inventory."""
        return list(self.cohort.check_seeds(seeds))

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Reset all slots in this cohort and return initial VLM tool observations."""
        results = self.cohort.reset_macro(env_seeds=env_seeds)
        self._sync_runtime_metadata()
        self._capture_sensor_cache(results)
        for slot_idx, item in enumerate(results):
            self._slot_states[slot_idx] = item.get("state")
            self._slot_gripper_cmds[slot_idx] = {"left": "open", "right": "open"}
            self._slot_remaining_budget[slot_idx] = self._step_limit
            self._slot_done[slot_idx] = bool(item.get("done", False))
            item["native_budget"] = self._step_limit
            item["budget_left_pct"] = 100
            item["cameras"] = list(self._slot_cameras[slot_idx])
        compress = (
            self._png_compress_level
            if encode_png_compress_level is None
            else int(encode_png_compress_level)
        )
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(
                results, compress, overlay_coord_ruler=overlay_coord_ruler
            )
        return results

    def step_macro(
        self,
        actions: list[dict[str, Any] | None],
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Execute one VLM motion command (or raw macro delta) per active slot."""
        if len(actions) != self._num_envs:
            raise ValueError(f"Expected {self._num_envs} commands, got {len(actions)}")
        prev_states = list(self._slot_states)
        exact_states = self._read_exact_quantities()
        macro_actions: list[dict[str, dict[str, float]] | None] = []
        next_gripper_cmds: list[dict[str, str]] = [
            dict(cmds) for cmds in self._slot_gripper_cmds
        ]
        for slot_idx, cmd in enumerate(actions):
            if cmd is None or self._slot_done[slot_idx]:
                macro_actions.append(None)
                continue
            ref_state = exact_states[slot_idx] or prev_states[slot_idx]
            if ref_state is None:
                macro_actions.append(None)
                continue
            macro, updated_gcmds = translate_tool_cmd_to_macro_action(
                cmd, ref_state, self._slot_gripper_cmds[slot_idx]
            )
            macro_actions.append(macro)
            next_gripper_cmds[slot_idx] = updated_gcmds

        results = self.cohort.step_macro(macro_actions)
        self._capture_sensor_cache(results)

        for slot_idx, item in enumerate(results):
            if actions[slot_idx] is None:
                continue
            native_steps = int(item.get("native_steps", 0))
            self._slot_remaining_budget[slot_idx] = max(
                self._slot_remaining_budget[slot_idx] - native_steps, 0
            )
            budget_left_pct = int(
                round(
                    100.0
                    * self._slot_remaining_budget[slot_idx]
                    / max(self._step_limit, 1)
                )
            )
            self._slot_gripper_cmds[slot_idx] = next_gripper_cmds[slot_idx]
            curr_state = item.get("state")
            self._slot_states[slot_idx] = curr_state
            self._slot_done[slot_idx] = bool(item.get("done", False))
            item["remaining_native_budget"] = self._slot_remaining_budget[slot_idx]
            item["budget_left_pct"] = budget_left_pct
            item["cameras"] = list(self._slot_cameras[slot_idx])
            item["feedback"] = build_robodojo_feedback(
                outcome=str(item.get("outcome") or "stopped"),
                prev_state=prev_states[slot_idx],
                curr_state=curr_state,
                gripper_cmds=self._slot_gripper_cmds[slot_idx],
                budget_left_pct=budget_left_pct,
                max_width_cm=self._max_gripper_width_cm,
            )

        compress = (
            self._png_compress_level
            if encode_png_compress_level is None
            else int(encode_png_compress_level)
        )
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(
                results, compress, overlay_coord_ruler=overlay_coord_ruler
            )
        return results

    def query_slot(self, slot: int, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query on one cohort slot."""
        idx = int(slot)
        if idx < 0 or idx >= self._num_envs:
            return {"error": f"invalid cohort slot {idx}"}
        if self._slot_done[idx]:
            return {"error": "episode_closed"}

        tool = str(request.get("tool", "")).strip()
        if tool == "pixel_to_3d":
            if not self._enable_depth_tools:
                return {"error": "depth_tools_disabled"}
            return project_robodojo_pixel_to_3d(
                list(request.get("points") or []),
                depth_maps=self._slot_depth[idx],
                cam_K=self._slot_K[idx],
                cam_T_world_from_cam=self._slot_T[idx],
                env_origin=self._env_origins[idx],
                last_state=self._slot_states[idx],
            )
        if tool == "zoom_crop":
            return crop_robodojo_zoom(
                request,
                rgb_maps=self._slot_rgb[idx],
                encode_fn=lambda img: encode_rgb_to_png_b64(
                    img, compress_level=self._png_compress_level
                ),
                overlay_coord_ruler=self._overlay_coord_ruler,
            )
        return {"error": f"unsupported query tool {tool!r}"}

    def close(self, clear_cache: bool = True) -> None:
        """Release simulator resources owned by this cohort."""
        try:
            self._png_executor.shutdown(wait=False)
        finally:
            self.cohort.close(clear_cache)
