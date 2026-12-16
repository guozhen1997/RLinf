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

"""Pure-Python VLM tool translation, feedback, and RGB-D query helpers for RoboDojo.

Kept free of Isaac Sim / Ray imports so every transformation, feedback rule,
and camera back-projection can be unit-tested on CPU and shared identically
between ``RoboDojoCohortProcess`` actors and host-side fallbacks.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from rlinf.agents.embodied.protocol import (
    ROBODOJO_ARMS,
    ROBODOJO_CAMERAS,
    ROBODOJO_SCHEMA,
    draw_coord_ruler,
)

# Robot base frame matching RoboDojo's BatchMotionController:
#   +x forward (world +y), +y left (world -x), +z up (world +z).
WORLD_TO_ROBOT = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
ORIGIN_CM = np.array([-45.0, 0.0, 76.5], dtype=np.float64)

# Generous workspace clip in robot base cm (prevents extreme IK targets).
ROBODOJO_WORKSPACE_LIMITS_CM: tuple[tuple[float, float], ...] = (
    (-20.0, 100.0),
    (-85.0, 85.0),
    (-15.0, 85.0),
)

ROBODOJO_CAMERA_TO_NATIVE: dict[str, str] = {
    "head": "cam_head",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}
ROBODOJO_IMAGE_KEYS: tuple[tuple[str, str], ...] = (
    ("full_image", "head"),
    ("left_wrist_image", "left_wrist"),
    ("right_wrist_image", "right_wrist"),
)
DEFAULT_MAX_GRIPPER_WIDTH_CM = 8.8


def zero_macro_action() -> dict[str, dict[str, float]]:
    """Return a zero relative-delta macro action matching BatchMotionController."""
    return {
        "left_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }


def rpy_to_matrix(rpy: Any) -> np.ndarray:
    """Fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(float(rpy[0])), math.sin(float(rpy[0]))
    cp, sp = math.cos(float(rpy[1])), math.sin(float(rpy[1]))
    cy, sy = math.cos(float(rpy[2])), math.sin(float(rpy[2]))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Invert :func:`rpy_to_matrix`, assigning yaw at gimbal lock."""
    sp = min(1.0, max(-1.0, -float(rot[2, 0])))
    if abs(sp) < 1.0 - 1e-9:
        return np.array(
            [
                math.atan2(float(rot[2, 1]), float(rot[2, 2])),
                math.asin(sp),
                math.atan2(float(rot[1, 0]), float(rot[0, 0])),
            ],
            dtype=np.float64,
        )
    return np.array(
        [0.0, math.asin(sp), math.atan2(-float(rot[0, 1]), float(rot[1, 1]))],
        dtype=np.float64,
    )


def is_raw_macro_action(cmd: Any) -> bool:
    """Return whether ``cmd`` is already a 4-key BatchMotionController delta dict."""
    return isinstance(cmd, dict) and all(part in cmd for part in ROBODOJO_SCHEMA)


def validate_raw_macro_action(action: dict[str, dict[str, float]]) -> None:
    """Validate a raw 4-key BatchMotionController relative delta dict."""
    if not isinstance(action, dict):
        raise ValueError("RoboDojo macro action must be a dict")
    for part, keys in ROBODOJO_SCHEMA.items():
        if part not in action or not isinstance(action[part], dict):
            raise ValueError(f"RoboDojo macro action missing dict {part!r}")
        for key in keys:
            if key not in action[part]:
                raise ValueError(f"RoboDojo macro action missing {part}.{key}")
            val = action[part][key]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(f"RoboDojo macro action {part}.{key} must be finite")


def _extract_arm_targets(cmd: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract per-arm axis dicts from either single-arm or dual-arm tool syntax."""
    if any(arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS):
        return {
            arm: dict(cmd[arm]) for arm in ROBODOJO_ARMS if cmd.get(arm) is not None
        }
    arm = str(cmd.get("arm", "")).strip().lower()
    if arm not in ROBODOJO_ARMS:
        raise ValueError(f"Expected arm in {ROBODOJO_ARMS}, got {arm!r}")
    return {arm: cmd}


def translate_tool_cmd_to_macro_action(
    cmd: dict[str, Any],
    current_state: dict[str, dict[str, float]],
    last_gripper_cmds: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Convert one VLM JSON motion command into a BatchMotionController delta dict.

    Supports ``move_to``, ``move_delta``, and ``set_gripper`` (single-arm or
    simultaneous dual-arm), plus direct passthrough of already-translated 4-key
    relative delta dicts.
    """
    gripper_cmds = dict(last_gripper_cmds or {"left": "open", "right": "open"})
    if is_raw_macro_action(cmd):
        validate_raw_macro_action(cmd)
        macro = {
            part: {k: float(cmd[part][k]) for k in keys}
            for part, keys in ROBODOJO_SCHEMA.items()
        }
        for arm in ROBODOJO_ARMS:
            dw = macro[f"{arm}_gripper"]["width"]
            if dw > 0.0:
                gripper_cmds[arm] = "open"
            elif dw < 0.0:
                gripper_cmds[arm] = "close"
        return macro, gripper_cmds

    tool = str(cmd.get("tool", "")).strip()
    macro = zero_macro_action()

    if tool == "move_to":
        arm_targets = _extract_arm_targets(cmd)
        for arm, target in arm_targets.items():
            cur = current_state[f"{arm}_arm"]
            out_arm = macro[f"{arm}_arm"]
            for idx, axis in enumerate(("x", "y", "z")):
                if target.get(axis) is not None:
                    lo, hi = ROBODOJO_WORKSPACE_LIMITS_CM[idx]
                    clipped = float(np.clip(float(target[axis]), lo, hi))
                    out_arm[axis] = clipped - float(cur[axis])
            for axis in ("roll", "pitch", "yaw"):
                if target.get(axis) is not None:
                    out_arm[axis] = float(target[axis]) - float(cur[axis])
        return macro, gripper_cmds

    if tool == "move_delta":
        arm_targets = _extract_arm_targets(cmd)
        for arm, target in arm_targets.items():
            cur = current_state[f"{arm}_arm"]
            out_arm = macro[f"{arm}_arm"]
            for idx, (axis, dkey) in enumerate((("x", "dx"), ("y", "dy"), ("z", "dz"))):
                if target.get(dkey) is not None:
                    lo, hi = ROBODOJO_WORKSPACE_LIMITS_CM[idx]
                    clipped = float(
                        np.clip(float(cur[axis]) + float(target[dkey]), lo, hi)
                    )
                    out_arm[axis] = clipped - float(cur[axis])
            droll = float(target.get("droll", 0.0) or 0.0)
            dpitch = float(target.get("dpitch", 0.0) or 0.0)
            dyaw = float(target.get("dyaw", 0.0) or 0.0)
            if abs(droll) > 1e-9 or abs(dpitch) > 1e-9 or abs(dyaw) > 1e-9:
                cur_rpy = np.array(
                    [float(cur["roll"]), float(cur["pitch"]), float(cur["yaw"])],
                    dtype=np.float64,
                )
                target_rot = rpy_to_matrix([droll, dpitch, dyaw]) @ rpy_to_matrix(
                    cur_rpy
                )
                target_rpy = matrix_to_rpy(target_rot)
                out_arm["roll"] = float(target_rpy[0]) - float(cur["roll"])
                out_arm["pitch"] = float(target_rpy[1]) - float(cur["pitch"])
                out_arm["yaw"] = float(target_rpy[2]) - float(cur["yaw"])
        return macro, gripper_cmds

    if tool == "set_gripper":
        has_dual = any(arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS)
        if has_dual:
            for arm in ROBODOJO_ARMS:
                if cmd.get(arm) is None:
                    continue
                gstate = str(cmd[arm]).strip().lower()
                if gstate not in ("open", "close"):
                    raise ValueError(f"Unsupported gripper state {gstate!r}")
                macro[f"{arm}_gripper"]["width"] = 1.0 if gstate == "open" else -1.0
                gripper_cmds[arm] = gstate
            return macro, gripper_cmds

        arm_sel = str(cmd.get("arm", "")).strip().lower()
        gstate = str(cmd.get("state", "")).strip().lower()
        if gstate not in ("open", "close"):
            raise ValueError(f"Unsupported gripper state {gstate!r}")
        arms = ROBODOJO_ARMS if arm_sel == "both" else (arm_sel,)
        for arm in arms:
            if arm not in ROBODOJO_ARMS:
                raise ValueError(f"Unsupported arm {arm_sel!r}")
            macro[f"{arm}_gripper"]["width"] = 1.0 if gstate == "open" else -1.0
            gripper_cmds[arm] = gstate
        return macro, gripper_cmds

    raise ValueError(f"Unsupported RoboDojo motion tool: {tool!r}")


def infer_robodojo_gripper_status(
    width_cm: float,
    last_gripper_cmd: str,
    *,
    max_width_cm: float = DEFAULT_MAX_GRIPPER_WIDTH_CM,
) -> str:
    """Infer proprioceptive gripper holding status without simulator oracle."""
    if str(last_gripper_cmd).lower() == "close":
        upper = max(float(max_width_cm) - 0.8, 1.0)
        if 0.4 < float(width_cm) < upper:
            return "holding_object"
        return "closed_empty"
    return "open"


def build_robodojo_feedback(
    *,
    outcome: str,
    prev_state: dict[str, dict[str, float]] | None,
    curr_state: dict[str, dict[str, float]] | None,
    gripper_cmds: dict[str, str],
    budget_left_pct: int,
    max_width_cm: float = DEFAULT_MAX_GRIPPER_WIDTH_CM,
) -> dict[str, Any]:
    """Build structured execution feedback matching LIBERO's schema for dual arms."""
    actual_delta_cm: dict[str, dict[str, float]] = {}
    gripper_status: dict[str, str] = {}
    for arm in ROBODOJO_ARMS:
        arm_key = f"{arm}_arm"
        grip_key = f"{arm}_gripper"
        if (
            prev_state is not None
            and curr_state is not None
            and arm_key in prev_state
            and arm_key in curr_state
        ):
            p = prev_state[arm_key]
            c = curr_state[arm_key]
            actual_delta_cm[arm] = {
                "dx": round(float(c["x"]) - float(p["x"]), 1) + 0.0,
                "dy": round(float(c["y"]) - float(p["y"]), 1) + 0.0,
                "dz": round(float(c["z"]) - float(p["z"]), 1) + 0.0,
            }
        else:
            actual_delta_cm[arm] = {"dx": 0.0, "dy": 0.0, "dz": 0.0}
        width = (
            float(curr_state[grip_key]["width"])
            if curr_state is not None and grip_key in curr_state
            else float(max_width_cm)
        )
        gripper_status[arm] = infer_robodojo_gripper_status(
            width,
            gripper_cmds.get(arm, "open"),
            max_width_cm=max_width_cm,
        )
    return {
        "outcome": str(outcome),
        "actual_delta_cm": actual_delta_cm,
        "gripper_status": gripper_status,
        "budget_left_pct": int(budget_left_pct),
    }


def project_robodojo_pixel_to_3d(
    points_in: list[dict[str, Any]],
    *,
    depth_maps: dict[str, np.ndarray],
    cam_K: dict[str, np.ndarray],
    cam_T_world_from_cam: dict[str, np.ndarray],
    env_origin: np.ndarray,
    last_state: dict[str, dict[str, float]] | None,
) -> dict[str, Any]:
    """Back-project normalized [0, 1000] image pixels into RoboDojo robot base cm.

    Isaac Sim / USD camera prims use the OpenGL camera convention
    (``+X`` right, ``+Y`` up, ``-Z`` forward) and ``get_world_pose()`` returns
    global stage coordinates that include ``env_origin``. Subtracting
    ``env_origin`` aligns the projected point with ``BatchMotionController``'s
    per-env relative robot base frame.
    """
    if not depth_maps:
        return {"error": "depth_tools_disabled"}

    origin = np.asarray(env_origin, dtype=np.float64).reshape(3)
    left_eef = (last_state or {}).get("left_arm")
    right_eef = (last_state or {}).get("right_arm")

    results: list[dict[str, Any]] = []
    for pt in points_in:
        cam = str(pt.get("camera", "")).strip().lower()
        if cam not in depth_maps:
            return {"error": f"unknown camera {cam!r}"}
        u_f = float(pt["u"])
        v_f = float(pt["v"])
        if not (0.0 <= u_f <= 1000.0 and 0.0 <= v_f <= 1000.0):
            return {"error": f"(u, v)=({u_f}, {v_f}) out of [0, 1000]"}

        depth_map = np.asarray(depth_maps[cam], dtype=np.float64)
        if depth_map.ndim == 3:
            depth_map = depth_map[:, :, 0]
        h, w = depth_map.shape[:2]
        c_f = u_f / 1000.0 * (w - 1)
        r_f = v_f / 1000.0 * (h - 1)
        c_idx = int(round(c_f))
        r_idx = int(round(r_f))

        r0, r1 = max(0, r_idx - 1), min(h, r_idx + 2)
        c0, c1 = max(0, c_idx - 1), min(w, c_idx + 2)
        patch = depth_map[r0:r1, c0:c1]
        valid = patch[np.isfinite(patch) & (patch > 0.01) & (patch < 5.0)]
        if valid.size == 0:
            return {"error": f"no valid depth at ({u_f}, {v_f}) on {cam}"}
        z_m = float(np.median(valid))

        K = np.asarray(cam_K[cam], dtype=np.float64)
        T_world_from_cam = np.asarray(cam_T_world_from_cam[cam], dtype=np.float64)
        # USD / OpenGL camera local frame: +X right, +Y up, -Z forward.
        p_cam = np.array(
            [
                (c_f - K[0, 2]) * z_m / K[0, 0],
                -(r_f - K[1, 2]) * z_m / K[1, 1],
                -z_m,
                1.0,
            ],
            dtype=np.float64,
        )
        p_world = (T_world_from_cam @ p_cam)[:3]
        p_env = p_world - origin
        p_robot_cm = WORLD_TO_ROBOT @ p_env * 100.0 - ORIGIN_CM

        entry: dict[str, Any] = {
            "camera": cam,
            "u": round(u_f, 1),
            "v": round(v_f, 1),
            "depth_cm": round(z_m * 100.0, 1),
            "pos_cm": {
                "x": round(float(p_robot_cm[0]), 1) + 0.0,
                "y": round(float(p_robot_cm[1]), 1) + 0.0,
                "z": round(float(p_robot_cm[2]), 1) + 0.0,
            },
        }
        if left_eef is not None:
            entry["delta_from_left_eef_cm"] = {
                "dx": round(float(p_robot_cm[0]) - float(left_eef["x"]), 1) + 0.0,
                "dy": round(float(p_robot_cm[1]) - float(left_eef["y"]), 1) + 0.0,
                "dz": round(float(p_robot_cm[2]) - float(left_eef["z"]), 1) + 0.0,
            }
        if right_eef is not None:
            entry["delta_from_right_eef_cm"] = {
                "dx": round(float(p_robot_cm[0]) - float(right_eef["x"]), 1) + 0.0,
                "dy": round(float(p_robot_cm[1]) - float(right_eef["y"]), 1) + 0.0,
                "dz": round(float(p_robot_cm[2]) - float(right_eef["z"]), 1) + 0.0,
            }
        if pt.get("label"):
            entry["label"] = str(pt["label"])
        results.append(entry)

    return {
        "payload": {"tool_result": "pixel_to_3d", "points": results},
        "image_data": None,
    }


def crop_robodojo_zoom(
    request: dict[str, Any],
    *,
    rgb_maps: dict[str, np.ndarray],
    encode_fn: Callable[[Any], str],
    overlay_coord_ruler: bool = True,
) -> dict[str, Any]:
    """Execute a zero-step ``zoom_crop`` query on a cached RoboDojo RGB frame."""
    from PIL import Image

    cam = str(request.get("camera", "")).strip().lower()
    if cam not in rgb_maps:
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

    rgb = np.asarray(rgb_maps[cam], dtype=np.uint8)
    h, w = rgb.shape[:2]
    x1 = int(round(u1 / 1000.0 * (w - 1)))
    x2 = max(x1 + 2, int(round(u2 / 1000.0 * (w - 1))))
    y1 = int(round(v1 / 1000.0 * (h - 1)))
    y2 = max(y1 + 2, int(round(v2 / 1000.0 * (h - 1))))
    crop = rgb[y1:y2, x1:x2]
    zoomed = np.asarray(
        Image.fromarray(crop).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    if overlay_coord_ruler:
        zoomed = draw_coord_ruler(zoomed, u_min=u1, u_max=u2, v_min=v1, v_max=v2)
    return {
        "payload": {
            "tool_result": "zoom_crop",
            "camera": cam,
            "bbox": [round(u1, 1), round(v1, 1), round(u2, 1), round(v2, 1)],
            "note": "Ruler shows ORIGINAL image (u, v) coordinates.",
        },
        "image_data": [encode_fn(zoomed)],
    }


__all__ = [
    "DEFAULT_MAX_GRIPPER_WIDTH_CM",
    "ORIGIN_CM",
    "ROBODOJO_CAMERAS",
    "ROBODOJO_CAMERA_TO_NATIVE",
    "ROBODOJO_IMAGE_KEYS",
    "ROBODOJO_WORKSPACE_LIMITS_CM",
    "WORLD_TO_ROBOT",
    "build_robodojo_feedback",
    "crop_robodojo_zoom",
    "infer_robodojo_gripper_status",
    "is_raw_macro_action",
    "matrix_to_rpy",
    "project_robodojo_pixel_to_3d",
    "rpy_to_matrix",
    "translate_tool_cmd_to_macro_action",
    "validate_raw_macro_action",
    "zero_macro_action",
]
