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

"""Pure-Python System-0 (S0) physical intent protocol, defaults, and feedback schema.

Kept strictly free of ``torch`` and simulator imports so ``protocol.py``,
``RobotUseEnv``, and CPU unit tests can validate and infer S0 intents directly.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

S0_MODES: tuple[str, ...] = ("off", "transparent", "intent_aware")

# Schema version & canonical physical conventions matching s0_mjwarp.specs (v2)
S0_SCHEMA_VERSION: int = 2
S0_EEF_APPROACH_AXIS: str = "+z"
S0_WRENCH_FRAME: str = "eef_local"

S0_SKILLS: tuple[str, ...] = (
    "track_pose",
    "compliant_insert",
    "articulated_follow",
    "adaptive_grasp",
    "surface_slide",
    "bimanual_couple",
)
S0_SINGLE_ARM_SKILLS: tuple[str, ...] = (
    "track_pose",
    "compliant_insert",
    "articulated_follow",
    "adaptive_grasp",
    "surface_slide",
)
SKILL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(S0_SKILLS)}

# Exact enum order matching s0_mjwarp.specs.COMPLIANCE_MODES (index 0..4)!
S0_COMPLIANCE_MODES: tuple[str, ...] = (
    "auto",
    "stiff",
    "soft_z",
    "compliant_xy",
    "full_soft",
)
COMPLIANCE_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(S0_COMPLIANCE_MODES)
}

_ALLOWED_S0_KEYS = frozenset({"skill", "compliance", "force_limit"})

EVENT_NAMES: tuple[str, ...] = (
    "RUNNING",
    "REACHED",
    "CONTACT_DETECTED",
    "JAMMED_RECOVERY",
    "SLIP_DETECTED",
    "FORCE_LIMIT_HIT",
    "WORKSPACE_CLAMPED",
)

DEFAULT_FORCE_LIMIT_N: dict[str, float] = {
    "libero": 18.0,
    "franka": 18.0,
    "robodojo": 18.0,
    "dual_arx5": 18.0,
    "dual_yam": 18.0,
    "so101": 8.0,
}

MIN_FORCE_LIMIT_N: float = 2.0
MAX_FORCE_LIMIT_N: float = 60.0

_INTERRUPT_EVENTS = frozenset(
    {"FORCE_LIMIT_HIT", "JAMMED_RECOVERY", "SLIP_DETECTED", "WORKSPACE_CLAMPED"}
)


def expected_schema_contract() -> dict[str, Any]:
    """Return the versioned S0 schema contract expected from trained checkpoints."""
    return {
        "schema_version": S0_SCHEMA_VERSION,
        "skill_names": list(S0_SKILLS),
        "compliance_modes": list(S0_COMPLIANCE_MODES),
        "eef_approach_axis": S0_EEF_APPROACH_AXIS,
        "wrench_frame": S0_WRENCH_FRAME,
    }


def normalize_s0_mode(raw: Any) -> str:
    """Normalize ``s0_mode`` configuration into ``'off' | 'transparent' | 'intent_aware'``."""
    if raw is None or raw is False:
        return "off"
    if raw is True:
        return "transparent"
    key = str(raw).strip().lower()
    if key in ("", "none", "false", "disabled", "off", "0"):
        return "off"
    if key not in S0_MODES:
        raise ValueError(f"s0_mode must be one of {S0_MODES}, got {raw!r}")
    return key


@dataclass(frozen=True)
class S0Intent:
    """Resolved physical execution intent passed from VLM (or defaults) to S0."""

    skill: str = "track_pose"
    compliance: str = "auto"
    force_limit_n: float = 18.0
    explicit: bool = False

    @property
    def skill_id(self) -> int:
        return SKILL_TO_ID[self.skill]

    @property
    def compliance_id(self) -> int:
        return COMPLIANCE_TO_ID[self.compliance]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "compliance": self.compliance,
            "force_limit": round(float(self.force_limit_n), 1),
        }


@dataclass(frozen=True)
class S0StepFeedback:
    """Structured physical telemetry returned by S0 after one macro tool execution."""

    event: str = "REACHED"
    peak_force_n: float = 0.0
    contact_axis: str = "none"
    slip_detected: bool = False
    residual_pos_cm: float = 0.0
    force_violation: bool = False
    steps_executed: int = 0
    skill: str = "track_pose"
    compliance: str = "auto"
    force_limit_n: float = 18.0
    hardware_force_ceiling_n: float = 18.0

    @property
    def is_interrupt(self) -> bool:
        return self.event in _INTERRUPT_EVENTS

    def to_feedback_dict(self) -> dict[str, Any]:
        """Compact JSON-safe summary attached under ``feedback['s0']`` for the VLM."""
        return {
            "event": self.event,
            "peak_force_n": round(float(self.peak_force_n), 1) + 0.0,
            "contact_axis": self.contact_axis,
            "slip": bool(self.slip_detected),
            "residual_pos_cm": round(float(self.residual_pos_cm), 1) + 0.0,
        }

    def to_metrics_dict(self) -> dict[str, Any]:
        """Detailed episode-level metrics forwarded in ``info['s0_metrics']``."""
        return {
            "event": self.event,
            "peak_force_n": float(self.peak_force_n),
            "contact_axis": self.contact_axis,
            "slip_detected": bool(self.slip_detected),
            "residual_pos_cm": float(self.residual_pos_cm),
            "force_violation": bool(self.force_violation),
            "is_interrupt": bool(self.is_interrupt),
            "steps_executed": int(self.steps_executed),
            "skill": self.skill,
            "compliance": self.compliance,
            "force_limit_n": float(self.force_limit_n),
            "hardware_force_ceiling_n": float(self.hardware_force_ceiling_n),
        }


def parse_s0_intent_fields(
    cmd: Mapping[str, Any],
    *,
    strict: bool = True,
    allowed_skills: Collection[str] | None = None,
    max_force_limit_n: float = MAX_FORCE_LIMIT_N,
) -> dict[str, Any] | None:
    """Extract and validate optional S0 fields from a VLM JSON motion command.

    Accepts either flat optional keys on the motion tool call:
        ``{"tool": "move_delta", "dz": -5.0, "compliance": "soft_z", "force_limit": 12.0}``
    or a nested ``"s0"`` block:
        ``{"tool": "move_delta", "dz": -5.0, "s0": {"skill": "compliant_insert", "compliance": "compliant_xy"}}``

    Returns ``None`` if the command carries no explicit S0 fields.
    Raises ``ValueError`` on invalid values or unknown keys inside ``"s0"`` when ``strict=True``.
    """
    raw_s0: dict[str, Any] = {}
    nested = cmd.get("s0")
    if nested is not None:
        if not isinstance(nested, Mapping):
            if strict:
                raise ValueError("s0 must be an object")
            return None
        unknown_keys = sorted(set(nested.keys()) - _ALLOWED_S0_KEYS)
        if unknown_keys and strict:
            raise ValueError(
                f"s0 contains unsupported keys {unknown_keys}; allowed: {sorted(_ALLOWED_S0_KEYS)}"
            )
        raw_s0.update({k: v for k, v in nested.items() if k in _ALLOWED_S0_KEYS})

    for key in ("skill", "compliance", "force_limit"):
        if cmd.get(key) is not None:
            raw_s0[key] = cmd[key]

    if not raw_s0:
        return None

    valid_skills = set(allowed_skills) if allowed_skills is not None else set(S0_SKILLS)
    eff_max_f = min(float(max_force_limit_n), MAX_FORCE_LIMIT_N)

    parsed: dict[str, Any] = {}
    if "skill" in raw_s0 and raw_s0["skill"] is not None:
        skill = str(raw_s0["skill"]).strip().lower()
        if skill not in valid_skills:
            if strict:
                raise ValueError(
                    f"s0.skill must be one of {sorted(valid_skills)}, got {raw_s0['skill']!r}"
                )
        else:
            parsed["skill"] = skill

    if "compliance" in raw_s0 and raw_s0["compliance"] is not None:
        comp = str(raw_s0["compliance"]).strip().lower()
        if comp not in COMPLIANCE_TO_ID:
            if strict:
                raise ValueError(
                    f"s0.compliance must be one of {list(S0_COMPLIANCE_MODES)}, "
                    f"got {raw_s0['compliance']!r}"
                )
        else:
            parsed["compliance"] = comp

    if "force_limit" in raw_s0 and raw_s0["force_limit"] is not None:
        val = raw_s0["force_limit"]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            if strict:
                raise ValueError("s0.force_limit must be a finite number")
        else:
            fval = float(val)
            if not math.isfinite(fval) or not (MIN_FORCE_LIMIT_N <= fval <= eff_max_f):
                if strict:
                    raise ValueError(
                        f"s0.force_limit must be within [{MIN_FORCE_LIMIT_N}, {eff_max_f}], "
                        f"got {val!r}"
                    )
            else:
                parsed["force_limit"] = round(fval, 2)

    return parsed or None


def infer_s0_intent(
    cmd: Mapping[str, Any],
    *,
    current_state: Mapping[str, Mapping[str, float]] | None = None,
    embodiment: str = "libero",
    default_force_limit_n: float | None = None,
) -> S0Intent:
    """Resolve an :class:`S0Intent` from explicit VLM fields or safe physical heuristics.

    Anti-reward-hack guarantee:
        The VLM may tighten ``force_limit`` downward for delicate contact tasks
        (``[MIN_FORCE_LIMIT_N, default_force_limit_n]``), but can NEVER raise
        ``force_limit`` above the hardware safety ceiling ``default_force_limit_n``.
    """
    emb_key = str(embodiment).strip().lower()
    hardware_ceiling = (
        float(default_force_limit_n)
        if default_force_limit_n is not None
        else DEFAULT_FORCE_LIMIT_N.get(emb_key, 18.0)
    )
    allowed_skills = (
        S0_SKILLS
        if emb_key in ("robodojo", "dual_arx5", "dual_yam")
        else S0_SINGLE_ARM_SKILLS
    )

    explicit_fields = parse_s0_intent_fields(
        cmd,
        strict=False,
        allowed_skills=allowed_skills,
        max_force_limit_n=MAX_FORCE_LIMIT_N,
    )
    is_explicit = explicit_fields is not None
    explicit_fields = explicit_fields or {}

    tool = str(cmd.get("tool", "")).strip().lower()

    default_skill = "track_pose"
    default_comp = "auto"

    if tool == "set_gripper":
        state_val = str(cmd.get("state", "")).strip().lower()
        dual_close = any(
            str(cmd.get(side, "")).strip().lower() == "close"
            for side in ("left", "right")
        )
        if state_val == "close" or dual_close:
            default_skill = "adaptive_grasp"
            default_comp = "auto"
    elif emb_key in ("robodojo", "dual_arx5", "dual_yam"):
        if cmd.get("left") is not None and cmd.get("right") is not None:
            default_skill = "bimanual_couple"
            default_comp = "auto"
    else:
        dz_cm = 0.0
        target_z_cm: float | None = None
        if tool == "move_delta" and cmd.get("dz") is not None:
            dz_cm = float(cmd["dz"])
            if current_state and "arm" in current_state and "z" in current_state["arm"]:
                target_z_cm = float(current_state["arm"]["z"]) + dz_cm
        elif tool == "move_to" and cmd.get("z") is not None:
            target_z_cm = float(cmd["z"])
            if current_state and "arm" in current_state and "z" in current_state["arm"]:
                dz_cm = target_z_cm - float(current_state["arm"]["z"])
        if dz_cm <= -3.0 and (target_z_cm is None or target_z_cm <= 8.0):
            default_comp = "soft_z"

    skill = str(explicit_fields.get("skill", default_skill))
    comp = str(explicit_fields.get("compliance", default_comp))
    if "skill" in explicit_fields and "compliance" not in explicit_fields:
        if skill == "compliant_insert":
            comp = "compliant_xy"
        elif skill == "surface_slide":
            comp = "soft_z"
        elif skill == "articulated_follow":
            comp = "full_soft"
        elif skill == "bimanual_couple":
            comp = "compliant_xy"

    # Clamp VLM-requested force_limit strictly downward against hardware_ceiling!
    requested_f = float(explicit_fields.get("force_limit", hardware_ceiling))
    force_limit = max(MIN_FORCE_LIMIT_N, min(hardware_ceiling, requested_f))

    return S0Intent(
        skill=skill,
        compliance=comp,
        force_limit_n=force_limit,
        explicit=is_explicit,
    )
