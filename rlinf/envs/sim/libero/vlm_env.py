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

"""LIBERO VLM-as-Policy environment hosted by RLinf's unified ``EnvServer``."""

from __future__ import annotations

import base64
import io
import multiprocessing as mp
import os
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Optional

from rlinf.agents.embodied.protocol import (
    LIBERO_CAMERAS,
    draw_coord_ruler,
    mirror_instruction,
    native_step_budget,
    reset_wait_steps,
)
from rlinf.envs.env import Env

__all__ = [
    "LiberoEpisodeBackend",
    "LiberoVlmEnv",
    "encode_rgb_to_png_b64",
]

_LIBERO_CAMERA_TO_MUJOCO = {
    "agentview": "agentview",
    "wrist": "robot0_eye_in_hand",
}


def encode_rgb_to_png_b64(image: Any) -> str:
    """Encode an HxWx3 uint8 numpy array (or PIL Image) to a base64 PNG string."""
    from PIL import Image

    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        pil_img = Image.fromarray(image).convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _detect_local_egl_device_ids() -> list[int]:
    """Return physical NVIDIA GPU indices for EGL rendering."""
    device_ids: list[int] = []
    try:
        for entry in os.listdir("/dev"):
            if entry.startswith("nvidia") and entry[6:].isdigit():
                device_ids.append(int(entry[6:]))
    except OSError:
        pass
    return sorted(device_ids)


def _parse_egl_device_ids(raw: Any) -> list[int]:
    if raw is None:
        return _detect_local_egl_device_ids()
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return [int(p) for p in parts]
    return [int(x) for x in raw]


class LiberoEpisodeBackend:
    """One stateful LIBERO simulator instance driven by unified JSON tool commands."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        camera_height: int = 512,
        camera_width: int = 512,
        reset_gripper_open: bool = True,
        num_steps_wait: Optional[int] = None,
        seed: int = 7,
        enable_milestone_verifier: bool = False,
        stagnation_max_turns: Optional[int] = None,
        stagnation_dist_delta_m: float = 0.02,
        enable_depth_tools: bool = True,
        overlay_coord_ruler: bool = True,
    ) -> None:
        self._spec = dict(spec)
        self._camera_height = int(camera_height)
        self._camera_width = int(camera_width)
        self._reset_gripper_open = bool(reset_gripper_open)
        self._num_steps_wait = num_steps_wait
        self._seed = int(seed)
        self._enable_milestone_verifier = bool(enable_milestone_verifier)
        self._stagnation_max_turns = (
            int(stagnation_max_turns)
            if stagnation_max_turns is not None and int(stagnation_max_turns) > 0
            else None
        )
        self._stagnation_dist_delta_m = float(stagnation_dist_delta_m)
        self._enable_depth_tools = bool(enable_depth_tools)
        self._overlay_coord_ruler = bool(overlay_coord_ruler)
        self._env: Any = None
        self._milestone_verifier: Any = None
        self._initial_native_budget = 0
        self._remaining_native_budget = 0
        self._done = False
        self._instruction = ""
        self._last_gripper_cmd = "open"
        self._render_cache: dict[tuple[int, int, bool], Any] = {}
        self._rgb_disp: dict[str, Any] = {}
        self._depth_m_raw: dict[str, Any] = {}
        self._cam_K: dict[str, Any] = {}
        self._cam_T_world_from_cam: dict[str, Any] = {}
        self._base_pos: Any = None
        self._base_rot: Any = None
        self._last_state: dict[str, dict[str, float]] = {}

    def _noop_render(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        *,
        camera_name: Optional[str] = None,
        depth: bool = False,
        mode: str = "offscreen",
        device_id: int = -1,
        segmentation: bool = False,
    ) -> Any:
        del camera_name, mode, device_id, segmentation
        import numpy as np

        h, w = height or 1, width or 1
        key = (h, w, depth)
        result = self._render_cache.get(key)
        if result is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            result = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = result
        return result

    @contextmanager
    def _no_render(self):
        from rlinf.envs.sim.libero.vlm_controller import _robosuite_env

        sim = _robosuite_env(self._env).sim
        render = sim.render
        sim.render = self._noop_render
        try:
            yield
        finally:
            sim.render = render

    def _capture_obs(self) -> tuple[dict[str, dict[str, float]], list[str]]:
        import numpy as np

        from rlinf.envs.sim.libero.utils import (
            get_libero_image,
            get_libero_wrist_image,
        )
        from rlinf.envs.sim.libero.vlm_controller import (
            _base,
            _robosuite_env,
            _round_state,
            measure_quantities,
        )

        scene = _robosuite_env(self._env)
        raw_obs = scene._get_observations(force_update=True)
        state = _round_state(measure_quantities(scene, raw_obs))
        self._last_state = state
        rgb_agent = get_libero_image(raw_obs).copy()
        rgb_wrist = get_libero_wrist_image(raw_obs).copy()
        self._rgb_disp = {"agentview": rgb_agent, "wrist": rgb_wrist}

        if self._enable_depth_tools:
            from robosuite.utils.camera_utils import (
                get_camera_extrinsic_matrix,
                get_camera_intrinsic_matrix,
                get_real_depth_map,
            )

            self._base_pos, self._base_rot = _base(scene)
            sim = scene.sim
            for alias, mj_cam in _LIBERO_CAMERA_TO_MUJOCO.items():
                raw_depth = raw_obs[f"{mj_cam}_depth"]
                if raw_depth.ndim == 3:
                    raw_depth = raw_depth[:, :, 0]
                self._depth_m_raw[alias] = get_real_depth_map(sim, raw_depth).astype(
                    np.float64
                )
                self._cam_K[alias] = get_camera_intrinsic_matrix(
                    sim, mj_cam, self._camera_height, self._camera_width
                ).astype(np.float64)
                self._cam_T_world_from_cam[alias] = get_camera_extrinsic_matrix(
                    sim, mj_cam
                ).astype(np.float64)

        img_agent = (
            draw_coord_ruler(rgb_agent) if self._overlay_coord_ruler else rgb_agent
        )
        img_wrist = (
            draw_coord_ruler(rgb_wrist) if self._overlay_coord_ruler else rgb_wrist
        )
        return state, [
            encode_rgb_to_png_b64(img_agent),
            encode_rgb_to_png_b64(img_wrist),
        ]

    def open(self) -> dict[str, Any]:
        """Create, reset, and settle the LIBERO episode; return Turn 0 obs."""
        import numpy as np

        from rlinf.envs.sim.libero.libero_env import (
            _init_libero,
            _repoint_libero_config,
        )
        from rlinf.envs.sim.libero.utils import get_benchmark_overridden

        _init_libero()
        import libero.libero as l_base
        from libero.libero.envs import OffScreenRenderEnv

        _repoint_libero_config(l_base)
        bddl_root = l_base.get_libero_path("bddl_files")

        suite_name = str(self._spec["task_suite_name"])
        task_id = int(self._spec["task_id"])
        trial_id = int(self._spec["trial_id"])
        suite = get_benchmark_overridden(suite_name)()
        task = suite.get_task(task_id)
        bddl_path = os.path.join(bddl_root, task.problem_folder, task.bddl_file)

        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=self._camera_height,
            camera_widths=self._camera_width,
            camera_depths=self._enable_depth_tools,
            hard_reset=False,
        )
        self._env.seed(self._seed)
        self._env.reset()
        init_states = suite.get_task_init_states(task_id)
        self._env.set_init_state(init_states[trial_id])

        wait_steps = reset_wait_steps(self._num_steps_wait)
        zero_action = np.zeros(7, dtype=np.float64)
        if self._reset_gripper_open:
            zero_action[-1] = -1.0
        with self._no_render():
            for _ in range(wait_steps):
                self._env.step(zero_action)

        source_suite = str(self._spec.get("source_suite", suite_name))
        self._initial_native_budget = native_step_budget(source_suite)
        self._remaining_native_budget = self._initial_native_budget
        self._instruction = str(
            self._spec.get("instruction") or mirror_instruction(str(task.language))
        )
        self._done = False
        self._last_gripper_cmd = "open" if self._reset_gripper_open else "close"
        if self._enable_milestone_verifier or self._stagnation_max_turns is not None:
            from rlinf.envs.sim.libero.milestone_verifier import LiberoMilestoneVerifier

            self._milestone_verifier = LiberoMilestoneVerifier(self._env)
        else:
            self._milestone_verifier = None
        state, image_data = self._capture_obs()
        return {
            "state": state,
            "image_data": image_data,
            "instruction": self._instruction,
            "cameras": list(LIBERO_CAMERAS),
            "native_budget": self._remaining_native_budget,
            "budget_left_pct": 100,
            "done": False,
            "reward": 0.0,
            "grasped": False,
            "lifted": False,
            "stagnated": False,
        }

    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query (pixel_to_3d / zoom_crop)."""
        import numpy as np
        from PIL import Image

        if self._env is None or self._done:
            return {"error": "episode_closed"}
        tool = str(request.get("tool", "")).strip()
        if tool == "pixel_to_3d":
            if not self._enable_depth_tools or not self._depth_m_raw:
                return {"error": "depth_tools_disabled"}
            points_in = request.get("points") or []
            results = []
            h, w = self._camera_height, self._camera_width
            eef = self._last_state["arm"]
            for pt in points_in:
                cam = str(pt["camera"]).lower()
                if cam not in self._depth_m_raw:
                    return {"error": f"unknown camera {cam!r}"}
                u_f = float(pt["u"])
                v_f = float(pt["v"])
                if not (0.0 <= u_f <= 1000.0 and 0.0 <= v_f <= 1000.0):
                    return {"error": f"(u, v)=({u_f}, {v_f}) out of [0, 1000]"}
                c_disp = int(round(u_f / 1000.0 * (w - 1)))
                r_disp = int(round(v_f / 1000.0 * (h - 1)))
                # Displayed LIBERO frames are 180-deg rotated (img[::-1, ::-1]).
                # Robosuite camera intrinsics/extrinsics match img[::-1, :] (OpenCV).
                r_cv = r_disp
                c_cv = (w - 1) - c_disp
                r_raw = (h - 1) - r_disp
                c_raw = (w - 1) - c_disp

                depth_map = self._depth_m_raw[cam]
                r0, r1 = max(0, r_raw - 1), min(h, r_raw + 2)
                c0, c1 = max(0, c_raw - 1), min(w, c_raw + 2)
                patch = depth_map[r0:r1, c0:c1]
                valid = patch[np.isfinite(patch) & (patch > 0.01) & (patch < 5.0)]
                if valid.size == 0:
                    return {"error": f"no valid depth at ({u_f}, {v_f}) on {cam}"}
                z_m = float(np.median(valid))
                K = self._cam_K[cam]
                p_cam = np.array(
                    [
                        (c_cv - K[0, 2]) * z_m / K[0, 0],
                        (r_cv - K[1, 2]) * z_m / K[1, 1],
                        z_m,
                        1.0,
                    ],
                    dtype=np.float64,
                )
                p_world = (self._cam_T_world_from_cam[cam] @ p_cam)[:3]
                p_base_cm = self._base_rot.T @ (p_world - self._base_pos) * 100.0
                entry: dict[str, Any] = {
                    "camera": cam,
                    "u": round(u_f, 1),
                    "v": round(v_f, 1),
                    "depth_cm": round(z_m * 100.0, 1),
                    "pos_cm": {
                        "x": round(float(p_base_cm[0]), 1),
                        "y": round(float(p_base_cm[1]), 1),
                        "z": round(float(p_base_cm[2]), 1),
                    },
                    "delta_from_eef_cm": {
                        "dx": round(float(p_base_cm[0] - eef["x"]), 1),
                        "dy": round(float(p_base_cm[1] - eef["y"]), 1),
                        "dz": round(float(p_base_cm[2] - eef["z"]), 1),
                    },
                }
                if pt.get("label"):
                    entry["label"] = str(pt["label"])
                results.append(entry)
            return {
                "payload": {"tool_result": "pixel_to_3d", "points": results},
                "image_data": None,
            }

        if tool == "zoom_crop":
            cam = str(request.get("camera", "")).lower()
            if cam not in self._rgb_disp:
                return {"error": f"unknown camera {cam!r}"}
            bbox = request.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return {"error": "bbox must be [u1, v1, u2, v2]"}
            u1, v1, u2, v2 = [float(x) for x in bbox]
            u1, u2 = sorted((max(0.0, min(1000.0, u1)), max(0.0, min(1000.0, u2))))
            v1, v2 = sorted((max(0.0, min(1000.0, v1)), max(0.0, min(1000.0, v2))))
            if u2 - u1 < 120.0:
                mid = 0.5 * (u1 + u2)
                u1 = max(0.0, min(880.0, mid - 60.0))
                u2 = u1 + 120.0
            if v2 - v1 < 120.0:
                mid = 0.5 * (v1 + v2)
                v1 = max(0.0, min(880.0, mid - 60.0))
                v2 = v1 + 120.0
            h, w = self._camera_height, self._camera_width
            x1 = int(round(u1 / 1000.0 * (w - 1)))
            x2 = max(x1 + 2, int(round(u2 / 1000.0 * (w - 1))))
            y1 = int(round(v1 / 1000.0 * (h - 1)))
            y2 = max(y1 + 2, int(round(v2 / 1000.0 * (h - 1))))
            crop = self._rgb_disp[cam][y1:y2, x1:x2]
            zoomed = np.asarray(
                Image.fromarray(crop).resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            zoomed = draw_coord_ruler(zoomed, u_min=u1, u_max=u2, v_min=v1, v_max=v2)
            return {
                "payload": {
                    "tool_result": "zoom_crop",
                    "camera": cam,
                    "bbox": [round(u1, 1), round(v1, 1), round(u2, 1), round(v2, 1)],
                    "note": "Ruler shows ORIGINAL image (u, v) coordinates.",
                },
                "image_data": [encode_rgb_to_png_b64(zoomed)],
            }

        return {"error": f"unsupported query tool {tool!r}"}

    def step(self, action: Optional[dict[str, Any]]) -> dict[str, Any]:
        """Execute one motion tool command inside the simulator."""
        from rlinf.envs.sim.libero.vlm_controller import execute_command

        if self._env is None or self._done:
            return {
                "state": None,
                "feedback": None,
                "image_data": None,
                "done": True,
                "reward": 0.0,
                "success": False,
                "outcome": "already_done",
                "native_steps": 0,
                "remaining_native_budget": self._remaining_native_budget,
            }

        with self._no_render():
            result = execute_command(
                self._env,
                action,
                native_budget=self._remaining_native_budget,
                last_gripper_cmd=self._last_gripper_cmd,
            )
            if "last_gripper_cmd" in result:
                self._last_gripper_cmd = str(result["last_gripper_cmd"])
        self._remaining_native_budget = max(
            self._remaining_native_budget - int(result["native_steps"]), 0
        )
        success = bool(result["success"])
        outcome = str(result["outcome"])
        grasped = success
        lifted = success
        stagnated = False
        if self._milestone_verifier is not None:
            snap = self._milestone_verifier.step_update(
                success=success,
                stagnation_dist_delta_m=self._stagnation_dist_delta_m,
            )
            grasped = bool(snap.grasped)
            lifted = bool(snap.lifted)
            if (
                not success
                and self._stagnation_max_turns is not None
                and self._milestone_verifier.supported
                and snap.stagnant_turns >= self._stagnation_max_turns
            ):
                stagnated = True
                outcome = "stagnated"
        done = bool(result["done"]) or self._remaining_native_budget <= 0 or stagnated
        self._done = done
        feedback = result.get("feedback")
        budget_left_pct = int(
            round(
                100.0
                * self._remaining_native_budget
                / max(self._initial_native_budget, 1)
            )
        )
        if isinstance(feedback, dict):
            feedback = dict(feedback)
            feedback["budget_left_pct"] = budget_left_pct
        state = result.get("state")
        image_data = None
        if not done:
            state, image_data = self._capture_obs()
        return {
            "state": state,
            "feedback": feedback,
            "image_data": image_data,
            "cameras": list(LIBERO_CAMERAS),
            "done": done,
            "reward": float(result["reward"]),
            "success": success,
            "outcome": outcome,
            "native_steps": int(result["native_steps"]),
            "remaining_native_budget": self._remaining_native_budget,
            "budget_left_pct": budget_left_pct,
            "grasped": grasped,
            "lifted": lifted,
            "stagnated": stagnated,
        }

    def close(self) -> None:
        """Release the underlying simulator instance (idempotent)."""
        env = self._env
        self._env = None
        self._milestone_verifier = None
        self._done = True
        self._render_cache.clear()
        self._rgb_disp.clear()
        self._depth_m_raw.clear()
        self._cam_K.clear()
        self._cam_T_world_from_cam.clear()
        self._base_pos = None
        self._base_rot = None
        self._last_state.clear()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def _libero_slot_worker_main(conn: Any, init_kwargs: dict[str, Any]) -> None:
    """Run one LIBERO backend inside a dedicated spawned process.

    MuJoCo's OSMesa/EGL OpenGL contexts are thread-local and not thread-safe;
    isolating each ``EnvServer`` slot in a reusable spawned child process avoids
    cross-thread ``GLContext.free()`` segfaults and eliminates GIL contention.
    """
    init_kwargs = dict(init_kwargs)
    egl_device_id = init_kwargs.pop("egl_device_id", None)
    if egl_device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id)
        os.environ["EGL_DEVICE_ID"] = str(egl_device_id)
    backend: Optional[LiberoEpisodeBackend] = None
    try:
        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break
            if cmd == "shutdown":
                break
            try:
                if cmd == "open":
                    if backend is not None:
                        backend.close()
                    backend = LiberoEpisodeBackend(payload, **init_kwargs)
                    conn.send(("ok", backend.open()))
                elif cmd == "step":
                    if backend is None:
                        raise RuntimeError("LIBERO slot received step before open.")
                    conn.send(("ok", backend.step(payload)))
                elif cmd == "query":
                    if backend is None:
                        raise RuntimeError("LIBERO slot received query before open.")
                    conn.send(("ok", backend.query(payload)))
                elif cmd == "close":
                    if backend is not None:
                        backend.close()
                        backend = None
                    conn.send(("ok", None))
                else:
                    raise ValueError(f"Unknown LIBERO slot command: {cmd!r}")
            except Exception as exc:
                conn.send(("err", f"{type(exc).__name__}: {exc}"))
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


class _SubprocessLiberoSlot:
    """Persistent spawned child process hosting one ``LiberoEpisodeBackend``."""

    def __init__(self, init_kwargs: dict[str, Any]) -> None:
        self._init_kwargs = dict(init_kwargs)
        self._parent_conn: Any = None
        self._proc: Any = None
        self._spawn()

    def _spawn(self) -> None:
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_libero_slot_worker_main,
            args=(child_conn, self._init_kwargs),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._parent_conn = parent_conn
        self._proc = proc

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def request(self, cmd: str, payload: Any = None) -> Any:
        if not self.alive:
            self.shutdown()
            self._spawn()
        assert self._parent_conn is not None
        try:
            self._parent_conn.send((cmd, payload))
            status, result = self._parent_conn.recv()
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.shutdown()
            raise RuntimeError(
                f"LIBERO slot process crashed during {cmd}: {exc}"
            ) from exc
        if status != "ok":
            raise RuntimeError(str(result))
        return result

    def shutdown(self) -> None:
        conn = self._parent_conn
        proc = self._proc
        self._parent_conn = None
        self._proc = None
        if conn is not None:
            try:
                if proc is not None and proc.is_alive():
                    conn.send(("shutdown", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class LiberoVlmEnv(Env):
    """Unified PR #2107 ``Env`` wrapping a process-isolated LIBERO VLM episode.

    Hosted by ``EnvServer.from_name("libero_vlm", num_slots=..., env_cfg=...)``
    and driven directly by ``EnvClient`` over HTTP / zero-pickle transport:

    - ``reset(options=spec)`` opens/resets the episode and returns ``(obs, info)``
    - ``step(action)`` executes a JSON tool command and returns ``(obs, reward, terminated, truncated, info)``
    - ``query(request)`` runs zero-step ``pixel_to_3d`` / ``zoom_crop`` via ``/rpc``
    - ``on_release()`` closes the active episode while keeping the MuJoCo child process warm
    - ``close()`` shuts down the child process on server teardown
    """

    STATIC_SPEC = {
        "embodiment": "libero",
        "group_pinned": False,
        "cameras": list(LIBERO_CAMERAS),
    }
    _EGL_SLOT_LOCK = threading.Lock()
    _EGL_SLOT_COUNTER = 0

    def __init__(
        self,
        cfg: Any = None,
        *,
        seed_offset: Optional[int] = None,
        use_subprocess: bool = True,
    ) -> None:
        raw_stag = _cfg_get(cfg, "stagnation_max_turns", None)
        egl_ids = (
            _parse_egl_device_ids(_cfg_get(cfg, "egl_device_ids", None))
            if os.environ.get("MUJOCO_GL", "egl").lower() == "egl"
            else []
        )
        if egl_ids:
            if seed_offset is None:
                with self._EGL_SLOT_LOCK:
                    slot_idx = LiberoVlmEnv._EGL_SLOT_COUNTER
                    LiberoVlmEnv._EGL_SLOT_COUNTER += 1
            else:
                slot_idx = int(seed_offset)
            egl_device_id = egl_ids[slot_idx % len(egl_ids)]
        else:
            egl_device_id = None
        self._init_kwargs: dict[str, Any] = {
            "camera_height": int(_cfg_get(cfg, "camera_height", 512)),
            "camera_width": int(_cfg_get(cfg, "camera_width", 512)),
            "reset_gripper_open": bool(_cfg_get(cfg, "reset_gripper_open", True)),
            "num_steps_wait": _cfg_get(cfg, "num_steps_wait", None),
            "seed": int(_cfg_get(cfg, "seed", 7)),
            "enable_milestone_verifier": bool(
                _cfg_get(cfg, "enable_milestone_verifier", False)
            ),
            "stagnation_max_turns": (
                int(raw_stag) if raw_stag is not None and int(raw_stag) > 0 else None
            ),
            "stagnation_dist_delta_m": float(
                _cfg_get(cfg, "stagnation_dist_delta_m", 0.02)
            ),
            "enable_depth_tools": bool(_cfg_get(cfg, "enable_depth_tools", True)),
            "overlay_coord_ruler": bool(_cfg_get(cfg, "overlay_coord_ruler", True)),
            "egl_device_id": egl_device_id,
        }
        self._use_subprocess = bool(_cfg_get(cfg, "use_subprocess", use_subprocess))
        self._slot: Optional[_SubprocessLiberoSlot] = None
        self._inline_backend: Optional[LiberoEpisodeBackend] = None

    def spec(self) -> dict[str, Any]:
        return dict(self.STATIC_SPEC)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        episode_spec = dict(options or {})
        if seed is not None and "seed" not in episode_spec:
            episode_spec["seed"] = int(seed)
        if self._use_subprocess:
            if self._slot is None:
                self._slot = _SubprocessLiberoSlot(self._init_kwargs)
            obs = self._slot.request("open", episode_spec)
        else:
            if self._inline_backend is not None:
                self._inline_backend.close()
            kw = {k: v for k, v in self._init_kwargs.items() if k != "egl_device_id"}
            self._inline_backend = LiberoEpisodeBackend(episode_spec, **kw)
            obs = self._inline_backend.open()
        info = {
            "embodiment": "libero",
            "cameras": list(obs.get("cameras") or LIBERO_CAMERAS),
            "native_budget": obs.get("native_budget"),
        }
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._use_subprocess:
            if self._slot is None:
                raise RuntimeError("LiberoVlmEnv.step() called before reset().")
            res = self._slot.request("step", action)
        else:
            if self._inline_backend is None:
                raise RuntimeError("LiberoVlmEnv.step() called before reset().")
            res = self._inline_backend.step(action)
        done = bool(res.get("done", False))
        success = bool(res.get("success", False))
        terminated = done and success
        truncated = done and not success
        reward = float(res.get("reward", 0.0))
        obs = {
            "state": res.get("state"),
            "image_data": res.get("image_data"),
            "feedback": res.get("feedback"),
            "budget_left_pct": res.get("budget_left_pct"),
            "cameras": list(res.get("cameras") or LIBERO_CAMERAS),
        }
        info = {
            "done": done,
            "success": success,
            "outcome": res.get("outcome"),
            "native_steps": int(res.get("native_steps", 0)),
            "remaining_native_budget": res.get("remaining_native_budget"),
            "budget_left_pct": res.get("budget_left_pct"),
            "grasped": bool(res.get("grasped", success)),
            "lifted": bool(res.get("lifted", success)),
            "stagnated": bool(res.get("stagnated", False)),
            "env_end_reason": res.get("env_end_reason"),
        }
        return obs, reward, terminated, truncated, info

    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run a zero-step sensor query (``pixel_to_3d`` or ``zoom_crop``)."""
        if self._use_subprocess:
            if self._slot is None:
                return {"error": "episode_closed"}
            return self._slot.request("query", request)
        if self._inline_backend is None:
            return {"error": "episode_closed"}
        return self._inline_backend.query(request)

    def on_release(self) -> None:
        """Close the active episode while keeping the warm child process alive."""
        if self._use_subprocess:
            if self._slot is not None and self._slot.alive:
                try:
                    self._slot.request("close")
                except Exception:
                    self._slot.shutdown()
        elif self._inline_backend is not None:
            self._inline_backend.close()
            self._inline_backend = None

    def close(self) -> None:
        """Shut down the backing simulator process cleanly."""
        if self._slot is not None:
            self._slot.shutdown()
            self._slot = None
        if self._inline_backend is not None:
            self._inline_backend.close()
            self._inline_backend = None
