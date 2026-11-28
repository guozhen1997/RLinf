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

"""Step 2 core: controlled perturbation injection and recovery metadata."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from rlinf.models.embodiment.qwen_vlm.protocol import round_state


@dataclass(frozen=True)
class PerturbationConfig:
    """Configuration for controlled perturbation & failure-recovery episodes."""

    enabled: bool = True
    recovery_ratio: float = 0.35
    min_xy_offset_cm: float = 2.5
    max_xy_offset_cm: float = 4.5
    min_z_offset_cm: float = 1.5
    max_z_offset_cm: float = 3.5
    max_yaw_offset_rad: float = 0.25
    modes: tuple[str, ...] = ("xy_miss", "z_short", "premature_close")


@dataclass
class PerturbationEvent:
    """Records one injected perturbation so the adapter and CoT stage can recover."""

    mode: str
    target_part: str
    gripper_part: str | None
    injected_delta: dict[str, dict[str, float]]
    original_action: dict[str, dict[str, float]]
    perturbed_action: dict[str, dict[str, float]]
    phase_tag: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_active_arm_and_gripper(
    action: dict[str, dict[str, float]],
    schema: dict[str, tuple[str, ...]],
) -> tuple[str, str | None]:
    """Pick the arm part with the largest motion (and its paired gripper)."""
    arm_parts = [p for p, qs in schema.items() if "x" in qs and "y" in qs and "z" in qs]
    if not arm_parts:
        raise ValueError(f"Schema has no Cartesian arm part: {schema}")

    best_arm = max(
        arm_parts,
        key=lambda p: sum(abs(float(action[p][a])) for a in ("x", "y", "z")),
    )
    if best_arm == "arm" and "gripper" in schema:
        return best_arm, "gripper"
    paired = best_arm.replace("_arm", "_gripper")
    if paired in schema:
        return best_arm, paired
    grippers = [p for p, qs in schema.items() if "width" in qs]
    return best_arm, (grippers[0] if grippers else None)


def apply_perturbation(
    action: dict[str, dict[str, float]],
    schema: dict[str, tuple[str, ...]],
    cfg: PerturbationConfig,
    rng: random.Random,
    *,
    phase_tag: str = "",
    forced_mode: str | None = None,
) -> tuple[dict[str, dict[str, float]], PerturbationEvent]:
    """Perturb one planned macro-action to induce a realistic, recoverable error.

    Supported modes:
    - ``xy_miss``: adds a bounded 2.5-4.5 cm lateral offset in XY (plus slight yaw).
    - ``z_short``: stops 1.5-3.5 cm higher than intended along +Z.
    - ``premature_close``: closes the gripper early while partially offset above target.
    """
    arm_part, gripper_part = _select_active_arm_and_gripper(action, schema)
    modes = list(cfg.modes)
    if gripper_part is None and "premature_close" in modes:
        modes.remove("premature_close")
    if not modes:
        modes = ["xy_miss"]

    mode = forced_mode if forced_mode is not None else rng.choice(modes)
    perturbed = copy.deepcopy(action)
    injected: dict[str, dict[str, float]] = {
        part: dict.fromkeys(qs, 0.0) for part, qs in schema.items()
    }

    if mode == "xy_miss":
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(cfg.min_xy_offset_cm, cfg.max_xy_offset_cm)
        dx = round(radius * math.cos(angle), 1)
        dy = round(radius * math.sin(angle), 1)
        dyaw = round(rng.uniform(-cfg.max_yaw_offset_rad, cfg.max_yaw_offset_rad), 2)
        perturbed[arm_part]["x"] = float(perturbed[arm_part]["x"]) + dx
        perturbed[arm_part]["y"] = float(perturbed[arm_part]["y"]) + dy
        if "yaw" in perturbed[arm_part]:
            perturbed[arm_part]["yaw"] = float(perturbed[arm_part]["yaw"]) + dyaw
            injected[arm_part]["yaw"] = dyaw
        injected[arm_part]["x"] = dx
        injected[arm_part]["y"] = dy
        summary = (
            f"lateral misalignment ({dx:+.1f} cm in x, {dy:+.1f} cm in y) on {arm_part}"
        )
    elif mode == "z_short":
        dz = round(rng.uniform(cfg.min_z_offset_cm, cfg.max_z_offset_cm), 1)
        dx = round(rng.uniform(-1.5, 1.5), 1)
        dy = round(rng.uniform(-1.5, 1.5), 1)
        perturbed[arm_part]["z"] = float(perturbed[arm_part]["z"]) + dz
        perturbed[arm_part]["x"] = float(perturbed[arm_part]["x"]) + dx
        perturbed[arm_part]["y"] = float(perturbed[arm_part]["y"]) + dy
        injected[arm_part]["z"] = dz
        injected[arm_part]["x"] = dx
        injected[arm_part]["y"] = dy
        summary = f"stopped {dz:+.1f} cm too high with slight XY drift ({dx:+.1f}, {dy:+.1f} cm)"
    elif mode == "premature_close":
        dz = round(rng.uniform(cfg.min_z_offset_cm, cfg.max_z_offset_cm), 1)
        perturbed[arm_part]["z"] = float(perturbed[arm_part]["z"]) + dz
        injected[arm_part]["z"] = dz
        if gripper_part is not None:
            perturbed[gripper_part]["width"] = -8.0
            injected[gripper_part]["width"] = -8.0
        summary = (
            f"closed {gripper_part} prematurely while {dz:+.1f} cm above the target"
        )
    else:
        raise ValueError(f"Unsupported perturbation mode: {mode!r}")

    perturbed = round_state(perturbed)
    injected = round_state(injected)
    event = PerturbationEvent(
        mode=mode,
        target_part=arm_part,
        gripper_part=gripper_part,
        injected_delta=injected,
        original_action=round_state(action),
        perturbed_action=perturbed,
        phase_tag=phase_tag,
        summary=summary,
    )
    return perturbed, event


def choose_perturbation_index(
    phase_tags: list[str],
    rng: random.Random,
) -> int | None:
    """Choose a salient waypoint index to perturb (preferring pre_grasp / pre_place)."""
    if len(phase_tags) < 3:
        return None
    preferred = [
        i
        for i, tag in enumerate(phase_tags)
        if tag in ("pre_grasp", "pre_place", "approach_obj", "approach_dst")
    ]
    if preferred:
        return rng.choice(preferred)
    # Fallback for HDF5-segmented trajectories without explicit semantic tags:
    # pick an interior waypoint in the middle 60% of the episode.
    lo = max(1, len(phase_tags) // 5)
    hi = max(lo + 1, (len(phase_tags) * 4) // 5)
    return rng.randrange(lo, hi)
