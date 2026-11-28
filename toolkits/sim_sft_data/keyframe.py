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

"""Step 1 core: dense trajectory to relative macro-action keyframe segmentation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rlinf.models.embodiment.qwen_vlm.protocol import STATE_DECIMALS, round_state

_ANGLE_QUANTITIES = frozenset({"roll", "pitch", "yaw"})
_POS_QUANTITIES = ("x", "y", "z")


@dataclass(frozen=True)
class KeyframeConfig:
    """Thresholds controlling dense-to-macro keyframe extraction."""

    max_pos_delta_cm: float = 12.0
    min_pos_delta_cm: float = 0.6
    max_rot_delta_rad: float = 0.50
    min_rot_delta_rad: float = 0.06
    gripper_change_cm: float = 1.5
    direction_change_deg: float = 45.0
    direction_window_cm: float = 2.0
    pause_speed_cm: float = 0.15
    pause_min_move_cm: float = 2.5
    max_keyframes: int = 28


def wrap_angle_rad(delta: float) -> float:
    """Wrap an angle delta in radians into ``[-pi, pi]``."""
    return (float(delta) + math.pi) % (2.0 * math.pi) - math.pi


def compute_relative_action(
    current_state: dict[str, dict[str, float]],
    target_state: dict[str, dict[str, float]],
    schema: dict[str, tuple[str, ...]],
    *,
    gripper_deadband_cm: float = 0.8,
) -> dict[str, dict[str, float]]:
    """Compute a rounded relative macro-action taking ``current_state`` to ``target_state``.

    Angle deltas are wrapped to ``[-pi, pi]``. Small gripper fluctuations within
    ``gripper_deadband_cm`` are snapped to ``0.0`` so the gripper holds steady
    during transport rather than repeatedly opening or closing.
    """
    action: dict[str, dict[str, float]] = {}
    for part, quantities in schema.items():
        part_delta: dict[str, float] = {}
        curr_part = current_state[part]
        tgt_part = target_state[part]
        for name in quantities:
            raw_delta = float(tgt_part[name]) - float(curr_part[name])
            if name in _ANGLE_QUANTITIES:
                raw_delta = wrap_angle_rad(raw_delta)
            elif name == "width" and abs(raw_delta) < gripper_deadband_cm:
                raw_delta = 0.0
            precision = STATE_DECIMALS.get(name, 2)
            part_delta[name] = round(raw_delta, precision) + 0.0
        action[part] = part_delta
    return round_state(action)


def _arm_parts(schema: dict[str, tuple[str, ...]]) -> list[str]:
    return [
        part
        for part, qs in schema.items()
        if all(axis in qs for axis in _POS_QUANTITIES)
    ]


def _gripper_parts(schema: dict[str, tuple[str, ...]]) -> list[str]:
    return [part for part, qs in schema.items() if "width" in qs]


def _pos_vec(state: dict[str, dict[str, float]], part: str) -> np.ndarray:
    p = state[part]
    return np.array([float(p["x"]), float(p["y"]), float(p["z"])], dtype=np.float64)


def _rot_delta_norm(
    a: dict[str, dict[str, float]],
    b: dict[str, dict[str, float]],
    part: str,
    quantities: tuple[str, ...],
) -> float:
    sq = 0.0
    for q in quantities:
        if q in _ANGLE_QUANTITIES:
            d = wrap_angle_rad(float(b[part][q]) - float(a[part][q]))
            sq += d * d
    return math.sqrt(sq)


def _max_arm_displacement(
    a: dict[str, dict[str, float]],
    b: dict[str, dict[str, float]],
    arm_parts: list[str],
    schema: dict[str, tuple[str, ...]],
) -> tuple[float, float]:
    max_pos = 0.0
    max_rot = 0.0
    for part in arm_parts:
        pos_d = float(np.linalg.norm(_pos_vec(b, part) - _pos_vec(a, part)))
        rot_d = _rot_delta_norm(a, b, part, schema[part])
        max_pos = max(max_pos, pos_d)
        max_rot = max(max_rot, rot_d)
    return max_pos, max_rot


def _max_gripper_change(
    a: dict[str, dict[str, float]],
    b: dict[str, dict[str, float]],
    gripper_parts: list[str],
) -> float:
    if not gripper_parts:
        return 0.0
    return max(
        abs(float(b[part]["width"]) - float(a[part]["width"])) for part in gripper_parts
    )


def _direction_inflection(
    prev_kf: dict[str, dict[str, float]],
    curr: dict[str, dict[str, float]],
    nxt: dict[str, dict[str, float]],
    arm_parts: list[str],
    cfg: KeyframeConfig,
) -> bool:
    cos_thresh = math.cos(math.radians(cfg.direction_change_deg))
    for part in arm_parts:
        v1 = _pos_vec(curr, part) - _pos_vec(prev_kf, part)
        v2 = _pos_vec(nxt, part) - _pos_vec(curr, part)
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 >= cfg.direction_window_cm and n2 >= cfg.pause_speed_cm:
            cos_val = float(np.dot(v1, v2) / (n1 * n2))
            if cos_val < cos_thresh:
                return True
    return False


def segment_keyframes(
    states: list[dict[str, dict[str, float]]],
    schema: dict[str, tuple[str, ...]],
    cfg: KeyframeConfig | None = None,
) -> list[int]:
    """Select keyframe indices from a dense state trajectory.

    Returns strictly increasing indices into ``states`` (excluding index 0,
    which is the initial observation, and always including ``len(states) - 1``
    when the trajectory has at least two states). Each returned index is a
    target waypoint for one relative macro-action turn.
    """
    cfg = KeyframeConfig() if cfg is None else cfg
    n = len(states)
    if n <= 1:
        return []

    arms = _arm_parts(schema)
    grippers = _gripper_parts(schema)
    selected: list[int] = []
    last_idx = 0
    grip_event_active = False

    for idx in range(1, n - 1):
        prev_kf_state = states[last_idx]
        curr_state = states[idx]
        prev_state = states[idx - 1]
        next_state = states[idx + 1]

        step_grip = _max_gripper_change(prev_state, curr_state, grippers)
        cum_grip = _max_gripper_change(prev_kf_state, curr_state, grippers)
        next_grip = _max_gripper_change(curr_state, next_state, grippers)

        # Separate pre-grasp/pre-release positioning from gripper actuation.
        if not grip_event_active and next_grip >= cfg.gripper_change_cm * 0.25:
            pos_d, rot_d = _max_arm_displacement(
                prev_kf_state, curr_state, arms, schema
            )
            if pos_d >= cfg.min_pos_delta_cm or rot_d >= cfg.min_rot_delta_rad:
                selected.append(idx)
                last_idx = idx
            grip_event_active = True
            continue

        if grip_event_active:
            if (
                cum_grip >= cfg.gripper_change_cm
                and next_grip < cfg.gripper_change_cm * 0.15
            ):
                selected.append(idx)
                last_idx = idx
                grip_event_active = False
            continue

        if step_grip >= cfg.gripper_change_cm or cum_grip >= cfg.gripper_change_cm:
            selected.append(idx)
            last_idx = idx
            continue

        pos_d, rot_d = _max_arm_displacement(prev_kf_state, curr_state, arms, schema)
        if pos_d >= cfg.max_pos_delta_cm or rot_d >= cfg.max_rot_delta_rad:
            selected.append(idx)
            last_idx = idx
            continue

        # Detect a pause or sharp direction change (e.g. top of lift or pre-descend).
        step_pos, _ = _max_arm_displacement(curr_state, next_state, arms, schema)
        if pos_d >= cfg.pause_min_move_cm and step_pos < cfg.pause_speed_cm:
            selected.append(idx)
            last_idx = idx
            continue

        lookahead = states[min(idx + 3, n - 1)]
        if _direction_inflection(prev_kf_state, curr_state, lookahead, arms, cfg):
            selected.append(idx)
            last_idx = idx

    # Always append the terminal state if it differs meaningfully from the last keyframe.
    final_idx = n - 1
    if not selected or selected[-1] != final_idx:
        pos_d, rot_d = _max_arm_displacement(
            states[last_idx], states[final_idx], arms, schema
        )
        grip_d = _max_gripper_change(states[last_idx], states[final_idx], grippers)
        if (
            not selected
            or pos_d >= cfg.min_pos_delta_cm
            or rot_d >= cfg.min_rot_delta_rad
            or grip_d >= cfg.gripper_change_cm * 0.5
        ):
            selected.append(final_idx)

    # Prune if trajectory exceeded max_keyframes by merging smallest interior steps.
    while len(selected) > cfg.max_keyframes:
        best_drop = None
        best_cost = math.inf
        for k in range(len(selected) - 1):
            prev_i = 0 if k == 0 else selected[k - 1]
            curr_i = selected[k]
            next_i = selected[k + 1]
            grip_d = _max_gripper_change(states[prev_i], states[curr_i], grippers)
            if grip_d >= cfg.gripper_change_cm * 0.5:
                continue
            pos_d, rot_d = _max_arm_displacement(
                states[prev_i], states[next_i], arms, schema
            )
            cost = pos_d + rot_d * 10.0
            if cost < best_cost:
                best_cost = cost
                best_drop = k
        if best_drop is None:
            break
        selected.pop(best_drop)

    return selected
