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

"""Unit tests for VLM + System-0 (S0) protocol, schema contract, runtime, safety, and telemetry."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.agents.embodied.env_client import (
    EmbodiedEnvRouter,
    resolve_embodied_envs_cfg,
)
from rlinf.agents.embodied.protocol import InvalidAction, parse_command, system_prompt
from rlinf.agents.embodied.vlm_agent_loop import (
    EmbodiedVLMAgentLoopWorker,
    compute_s0_shaped_success_reward,
)
from rlinf.config import _validate_s0_cfg
from rlinf.envs.robot_use.libero.env import LiberoRobotUseEnv
from rlinf.envs.robot_use.robodojo.env import RoboDojoRobotUseEnv
from rlinf.envs.robot_use.robodojo.tools import (
    strip_s0_fields_for_robodojo,
    synthesize_robodojo_s0_feedback,
    translate_tool_cmd_to_macro_action,
)
from rlinf.envs.robot_use.s0.controller import S0LiberoRuntime, _signed_contact_axis
from rlinf.envs.robot_use.s0.model import (
    DUAL_ARX5_PROFILE,
    HISTORY_LEN,
    MAX_ARMS,
    PER_ARM_OBS_DIM,
    S0BaseStudentPolicy,
    S0ModelConfig,
    estimate_eef_wrench_np,
    load_s0_student_checkpoint,
)
from rlinf.envs.robot_use.s0.protocol import (
    COMPLIANCE_TO_ID,
    S0_COMPLIANCE_MODES,
    S0Intent,
    S0StepFeedback,
    expected_schema_contract,
    infer_s0_intent,
    normalize_s0_mode,
    parse_s0_intent_fields,
)
from rlinf.envs.robot_use.s0.telemetry import S0TelemetryRecorder
from rlinf.workers.agent.agent_loop import SessionBinding


def test_s0_schema_contract_enum_parity_and_intent_parsing():
    # Exact parity with s0_mjwarp.specs.COMPLIANCE_MODES (index 0..4)!
    assert S0_COMPLIANCE_MODES == (
        "auto",
        "stiff",
        "soft_z",
        "compliant_xy",
        "full_soft",
    )
    assert COMPLIANCE_TO_ID == {
        "auto": 0,
        "stiff": 1,
        "soft_z": 2,
        "compliant_xy": 3,
        "full_soft": 4,
    }
    contract = expected_schema_contract()
    assert contract["schema_version"] == 2
    assert contract["eef_approach_axis"] == "+z"
    assert contract["wrench_frame"] == "eef_local"

    # DUAL_ARX5_PROFILE synced with s0_mjwarp.specs.DUAL_ARX5_SPEC
    assert DUAL_ARX5_PROFILE.torque_limit == (24.0, 24.0, 20.0, 10.0, 5.0, 5.0)
    assert DUAL_ARX5_PROFILE.gripper_stroke_m == 0.08

    assert normalize_s0_mode(None) == "off"
    assert normalize_s0_mode(False) == "off"
    assert normalize_s0_mode(True) == "transparent"
    assert normalize_s0_mode("intent_aware") == "intent_aware"
    with pytest.raises(ValueError):
        normalize_s0_mode("unknown_mode")

    flat = parse_s0_intent_fields(
        {"tool": "move_delta", "dz": -5.0, "compliance": "soft_z", "force_limit": 12.5}
    )
    assert flat == {"compliance": "soft_z", "force_limit": 12.5}

    nested = parse_s0_intent_fields(
        {
            "tool": "move_to",
            "x": 40.0,
            "s0": {"skill": "compliant_insert", "compliance": "compliant_xy"},
        }
    )
    assert nested == {"skill": "compliant_insert", "compliance": "compliant_xy"}

    # Strict parsing rejects unknown keys inside nested "s0" dict (catches typos!)
    with pytest.raises(ValueError, match="unsupported keys"):
        parse_s0_intent_fields({"s0": {"complance": "soft_z"}}, strict=True)

    with pytest.raises(ValueError, match="s0.compliance"):
        parse_s0_intent_fields({"compliance": "force_guarded"})
    with pytest.raises(ValueError, match="s0.force_limit"):
        parse_s0_intent_fields({"force_limit": 200.0})


def test_infer_s0_intent_anti_reward_hack_clamping_and_heuristics():
    # Free-space lateral move -> auto compliance
    it_free = infer_s0_intent(
        {"tool": "move_delta", "dx": 5.0, "dy": -3.0, "dz": 0.0},
        current_state={"arm": {"x": 30.0, "y": 0.0, "z": 20.0}},
        embodiment="libero",
        default_force_limit_n=18.0,
    )
    assert it_free.skill == "track_pose"
    assert it_free.compliance == "auto"
    assert it_free.force_limit_n == 18.0
    assert not it_free.explicit

    # Anti-reward-hack: VLM requesting force_limit=60.0 MUST be clamped DOWN to hardware ceiling 18.0!
    it_hack = infer_s0_intent(
        {"tool": "move_delta", "dz": -5.0, "force_limit": 60.0},
        embodiment="libero",
        default_force_limit_n=18.0,
    )
    assert it_hack.force_limit_n == 18.0

    # VLM tightening force_limit downward (e.g., 8.0N) IS allowed!
    it_gentle = infer_s0_intent(
        {"tool": "move_delta", "dz": -5.0, "force_limit": 8.0},
        embodiment="libero",
        default_force_limit_n=18.0,
    )
    assert it_gentle.force_limit_n == 8.0

    # Low downward approach -> auto soft_z tabletop guard
    it_down = infer_s0_intent(
        {"tool": "move_delta", "dz": -6.0},
        current_state={"arm": {"x": 30.0, "y": 0.0, "z": 10.0}},
        embodiment="libero",
    )
    assert it_down.compliance == "soft_z"

    # Explicit skill auto-selects matching canonical compliance
    it_ins = infer_s0_intent(
        {"tool": "move_delta", "dz": -2.0, "s0": {"skill": "compliant_insert"}},
        embodiment="libero",
    )
    assert it_ins.skill == "compliant_insert"
    assert it_ins.compliance == "compliant_xy"
    assert it_ins.explicit

    # Dual-arm simultaneous move -> bimanual_couple
    it_bi = infer_s0_intent(
        {"tool": "move_delta", "left": {"dz": 5.0}, "right": {"dz": 5.0}},
        embodiment="robodojo",
    )
    assert it_bi.skill == "bimanual_couple"


def test_embodied_protocol_s0_prompts_single_vs_dual_arm():
    # Default enable_s0_controls=False stays 100% unchanged
    p_default = system_prompt("pick up bowl", embodiment="libero")
    assert "feedback.s0.event" not in p_default
    assert "force_limit" not in p_default

    # Single-arm LIBERO prompt must NOT advertise bimanual_couple or non-existent force_guarded!
    p_s0_lib = system_prompt(
        "pick up bowl", embodiment="libero", enable_s0_controls=True
    )
    assert "feedback.s0.event" in p_s0_lib
    assert "compliant_insert" in p_s0_lib
    assert "bimanual_couple" not in p_s0_lib
    assert "force_guarded" not in p_s0_lib
    assert "stiff" in p_s0_lib

    # Single-arm LIBERO parse_command rejects bimanual_couple
    bad_bi = (
        '```json\n{"tool": "move_delta", "dz": -2.0, "skill": "bimanual_couple"}\n```'
    )
    with pytest.raises(InvalidAction, match="s0.skill"):
        parse_command(bad_bi, embodiment="libero", enable_s0_controls=True)

    p_s0_rd = system_prompt(
        "stack bowls", embodiment="robodojo", enable_s0_controls=True
    )
    assert "bimanual_couple" in p_s0_rd
    assert "feedback.s0.event" in p_s0_rd

    txt = (
        "<think>descend softly</think>\n"
        '```json\n{"tool": "move_delta", "dz": -5.0, "compliance": "soft_z", '
        '"skill": "surface_slide", "force_limit": 14.0}\n```'
    )
    cmd_s0 = parse_command(txt, embodiment="libero", enable_s0_controls=True)
    assert cmd_s0["tool"] == "move_delta"
    assert cmd_s0["dz"] == -5.0
    assert cmd_s0["s0"] == {
        "skill": "surface_slide",
        "compliance": "soft_z",
        "force_limit": 14.0,
    }

    rd_txt = (
        '```json\n{"tool": "move_delta", "left": {"dz": 4.0}, "right": {"dz": 4.0}, '
        '"skill": "bimanual_couple", "compliance": "compliant_xy"}\n```'
    )
    cmd_rd = parse_command(rd_txt, embodiment="robodojo", enable_s0_controls=True)
    assert cmd_rd["s0"] == {"skill": "bimanual_couple", "compliance": "compliant_xy"}
    assert "s0" not in strip_s0_fields_for_robodojo(cmd_rd)

    state_rd = {
        "left_arm": {
            "x": 20.0,
            "y": 20.0,
            "z": 15.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 20.0,
            "y": -20.0,
            "z": 15.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "left_gripper": {"width": 8.0},
        "right_gripper": {"width": 8.0},
    }
    macro, _ = translate_tool_cmd_to_macro_action(cmd_rd, state_rd)
    assert macro["left_arm"]["z"] == pytest.approx(4.0)
    assert macro["right_arm"]["z"] == pytest.approx(4.0)


def test_s0_checkpoint_schema_validation_and_runtime_parity(tmp_path: Path):
    cfg = S0ModelConfig.nano()
    model = S0BaseStudentPolicy(cfg)

    # Checkpoint WITHOUT schema_contract must be rejected by default!
    legacy_path = tmp_path / "legacy.pt"
    torch.save({"cfg": cfg.__dict__, "model_state": model.state_dict()}, legacy_path)
    with pytest.raises(ValueError, match="schema_contract"):
        load_s0_student_checkpoint(str(legacy_path), device="cpu")

    # Checkpoint WITH mismatched compliance_modes must be rejected!
    bad_path = tmp_path / "bad_schema.pt"
    bad_contract = expected_schema_contract()
    bad_contract["compliance_modes"] = [
        "auto",
        "soft_z",
        "compliant_xy",
        "full_soft",
        "force_guarded",
    ]
    torch.save(
        {
            "cfg": cfg.__dict__,
            "model_state": model.state_dict(),
            "schema_contract": bad_contract,
        },
        bad_path,
    )
    with pytest.raises(ValueError, match="compliance_modes"):
        load_s0_student_checkpoint(str(bad_path), device="cpu")

    # Valid v2 schema_contract checkpoint loads strictly!
    ckpt_path = tmp_path / "student_v2.pt"
    torch.save(
        {
            "cfg": cfg.__dict__,
            "model_state": model.state_dict(),
            "schema_contract": expected_schema_contract(),
        },
        ckpt_path,
    )
    loaded = load_s0_student_checkpoint(str(ckpt_path), device="cpu")
    hist = torch.zeros(1, HISTORY_LEN, MAX_ARMS, PER_ARM_OBS_DIM)
    out = loaded.act_deterministic(
        hist,
        torch.tensor([0]),
        torch.tensor([0]),
        torch.zeros(1, 7),
        torch.tensor([[True, False]]),
    )
    assert out["action"].shape == (1, 2, 11)
    assert out["interrupt_probs"].shape == (1, 2, 4)

    runtime = S0LiberoRuntime(
        mode="intent_aware",
        checkpoint_path=str(ckpt_path),
        device="cpu",
    )
    J_fake = np.zeros((6, 7), dtype=np.float64)
    J_fake[:3, :3] = np.eye(3) * 0.4
    J_fake[3:, 3:6] = np.eye(3)

    # Free space (f=0, compliance=auto): zero position residual and 1.0 rigid stiffness!
    dp_free, drot_free, alpha_free, _ = runtime.infer_step(
        q=np.zeros(7),
        qd=np.zeros(7),
        tau_dist=np.zeros(7),
        eef_pos=np.array([0.4, 0.0, 0.3]),
        eef_rot=np.eye(3),
        eef_lin_vel=np.zeros(3),
        eef_ang_vel=np.zeros(3),
        wrench=np.zeros(6),
        grip_pos=0.08,
        grip_vel=0.0,
        target_pos=np.array([0.45, 0.0, 0.3]),
        target_rot=np.eye(3),
        target_grip=0.08,
        intent=S0Intent(skill="track_pose", compliance="auto", force_limit_n=18.0),
        J=J_fake,
        control_dt_s=0.05,
    )
    assert np.allclose(dp_free, 0.0)
    assert np.allclose(drot_free, 0.0)
    assert np.allclose(alpha_free, 1.0)

    # High contact triggers latch; reset_turn() clears latch so next turn has ZERO bleed!
    runtime.infer_step(
        q=np.zeros(7),
        qd=np.zeros(7),
        tau_dist=np.zeros(7),
        eef_pos=np.array([0.4, 0.0, 0.02]),
        eef_rot=np.eye(3),
        eef_lin_vel=np.zeros(3),
        eef_ang_vel=np.zeros(3),
        wrench=np.array([0.0, 0.0, 12.0, 0.0, 0.0, 0.0]),
        grip_pos=0.08,
        grip_vel=0.0,
        target_pos=np.array([0.4, 0.0, -0.02]),
        target_rot=np.eye(3),
        target_grip=0.08,
        intent=S0Intent(skill="surface_slide", compliance="soft_z", force_limit_n=18.0),
        J=J_fake,
    )
    assert runtime._contact_latch > 0.9
    runtime.reset_turn()
    assert runtime._contact_latch == 0.0
    assert len(runtime._history) == 0

    # Signed contact axis & separate lin/ang wrench damping accuracy
    assert _signed_contact_axis(np.array([0.2, -0.5, 14.0])) == "+z"
    assert _signed_contact_axis(np.array([-9.0, 1.0, 0.5])) == "-x"
    wr_rec = estimate_eef_wrench_np(
        J_fake, J_fake.T @ np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    )
    assert wr_rec[2] > 9.5


def test_s0_telemetry_pid_sharding_sim_state_and_robodojo_no_fake_violation(
    tmp_path: Path,
):
    base_log = tmp_path / "flywheel.jsonl"
    rec = S0TelemetryRecorder(base_log)
    assert f"_pid{os.getpid()}" in rec.path.name

    clean_fb = S0StepFeedback(event="REACHED", peak_force_n=1.2, residual_pos_cm=0.4)
    assert not rec.record(
        embodiment="libero",
        cmd={"tool": "move_delta", "dx": 5.0},
        intent=S0Intent(),
        feedback=clean_fb,
    )
    assert rec.count == 0

    fault_fb = S0StepFeedback(
        event="FORCE_LIMIT_HIT",
        peak_force_n=28.4,
        contact_axis="+z",
        residual_pos_cm=4.2,
        force_violation=True,
    )
    assert rec.record(
        embodiment="libero",
        cmd={"tool": "move_delta", "dz": -10.0},
        intent=S0Intent(compliance="soft_z", force_limit_n=18.0),
        feedback=fault_fb,
        task_meta={"task_id": 0},
        sim_state={"qpos": [0.1, 0.2], "qvel": [0.0, 0.0]},
    )
    assert rec.count == 1
    rows = [json.loads(line) for line in rec.path.read_text().splitlines()]
    assert rows[0]["pid"] == os.getpid()
    assert rows[0]["s0_metrics"]["event"] == "FORCE_LIMIT_HIT"
    assert rows[0]["sim_state"] == {"qpos": [0.1, 0.2], "qvel": [0.0, 0.0]}

    # RoboDojo proxy S0 feedback NEVER fabricates force_violation=True without a force sensor!
    prev_rd = {
        "left_arm": {
            "x": 20.0,
            "y": 20.0,
            "z": 15.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 20.0,
            "y": -20.0,
            "z": 15.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
    }
    curr_rd = {
        "left_arm": {
            "x": 20.0,
            "y": 20.0,
            "z": 14.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 20.0,
            "y": -20.0,
            "z": 15.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
    }
    _, rd_fb = synthesize_robodojo_s0_feedback(
        cmd={"tool": "move_delta", "arm": "left", "dz": -8.0, "compliance": "soft_z"},
        outcome="stopped",
        prev_state=prev_rd,
        curr_state=curr_rd,
    )
    assert rd_fb.event == "JAMMED_RECOVERY"
    assert rd_fb.contact_axis == "z"
    assert rd_fb.force_violation is False


def test_s0_reward_hierarchy_config_validation_and_static_specs(tmp_path: Path):
    r_safe = compute_s0_shaped_success_reward(
        10000,
        length_penalty_alpha=0.15,
        s0_force_violations=0,
        s0_safety_penalty_alpha=0.15,
    )
    r_unsafe = compute_s0_shaped_success_reward(
        10000,
        length_penalty_alpha=0.15,
        s0_force_violations=3,
        s0_safety_penalty_alpha=0.15,
        s0_max_violations=3,
    )
    r_worst_success = compute_s0_shaped_success_reward(
        60000,
        length_penalty_alpha=0.15,
        s0_force_violations=3,
        s0_safety_penalty_alpha=0.15,
        s0_max_violations=3,
    )
    assert r_safe == pytest.approx(1.0)
    assert r_unsafe == pytest.approx(0.85)
    assert r_worst_success == pytest.approx(0.70)
    assert r_safe > r_unsafe >= r_worst_success > 0.50 > 0.0

    # Fail-fast config validation in rlinf.config._validate_s0_cfg
    _validate_s0_cfg(
        OmegaConf.create(
            {
                "agentloop": {
                    "length_penalty_alpha": 0.15,
                    "s0_safety_penalty_alpha": 0.15,
                    "dense_reward_weight": 0.50,
                },
                "envs": {
                    "libero": {"s0_mode": "intent_aware", "s0_force_limit_n": 18.0}
                },
            }
        )
    )
    with pytest.raises(ValueError, match="s0_mode"):
        _validate_s0_cfg(OmegaConf.create({"envs": {"libero": {"s0_mode": "bogus"}}}))
    with pytest.raises(FileNotFoundError, match="s0_checkpoint_path"):
        _validate_s0_cfg(
            OmegaConf.create(
                {
                    "envs": {
                        "libero": {
                            "s0_mode": "intent_aware",
                            "s0_checkpoint_path": str(tmp_path / "does_not_exist.pt"),
                        }
                    }
                }
            )
        )

    lib_spec = LiberoRobotUseEnv.static_spec({"s0_mode": "intent_aware"})
    assert lib_spec["s0_mode"] == "intent_aware"
    assert lib_spec["enable_s0_controls"] is True

    lib_trans = LiberoRobotUseEnv.static_spec({"s0_mode": "transparent"})
    assert lib_trans["s0_mode"] == "transparent"
    assert lib_trans["enable_s0_controls"] is False

    rd_spec = RoboDojoRobotUseEnv.static_spec({"s0_mode": "off"})
    assert rd_spec["s0_mode"] == "off"
    assert rd_spec["enable_s0_controls"] is False

    resolved = resolve_embodied_envs_cfg(
        {
            "tools": {
                "embodied_env": {
                    "s0_mode": "intent_aware",
                    "s0_checkpoint_path": "/tmp/student.pt",
                    "s0_force_limit_n": 15.0,
                }
            },
            "data": {"task_suite_name": "libero_gso"},
        }
    )
    assert resolved["libero"]["env_cfg"]["s0_mode"] == "intent_aware"
    assert resolved["libero"]["env_cfg"]["s0_checkpoint_path"] == "/tmp/student.pt"


def test_agent_loop_s0_discovery_transparent_disable_and_schema_invariance():
    """Verify /health S0 discovery, transparent mode penalty disable, and invariant extra_fields_train."""

    class _FakeTokenizer:
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10] * max(1, len(text) // 12)

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return self._map[ids[0]]

        def __init__(self, mapping: dict[int, str]) -> None:
            self._map = mapping

    class _FakeProcessor:
        def __init__(self, tok: Any) -> None:
            self.tokenizer = tok

        def apply_chat_template(
            self, messages: list[dict[str, Any]], **_kw: Any
        ) -> str:
            return json.dumps(messages, default=str)

    class _FakeSessionProxy:
        def __init__(self, token_seq: list[list[int]]) -> None:
            self._seq = list(token_seq)
            self._idx = 0
            self.prompts: list[str] = []

        async def generate_multimodal(self, _gid, _sid, *, text, **_kw):
            self.prompts.append(text)
            out = self._seq[min(self._idx, len(self._seq) - 1)]
            self._idx += 1
            return {"output_ids": out, "finish_reason": {"type": "stop"}}

    class _FakeClient:
        def __init__(
            self,
            steps: list[tuple[dict, float, bool, bool, dict]],
            *,
            health_s0_mode: str = "intent_aware",
            health_s0_ctrl: bool = True,
        ) -> None:
            self._steps = list(steps)
            self._idx = 0
            self._health_s0_mode = health_s0_mode
            self._health_s0_ctrl = health_s0_ctrl
            self.received_cmds: list[dict[str, Any]] = []

        async def health(self):
            return {
                "slots": [{"url": "http://fake"}],
                "meta": {
                    "spec": {
                        "embodiment": "libero",
                        "s0_mode": self._health_s0_mode,
                        "enable_s0_controls": self._health_s0_ctrl,
                    }
                },
            }

        async def reset(self, **_kw):
            return (
                {
                    "instruction": "insert peg",
                    "state": {
                        "arm": {
                            "x": 30.0,
                            "y": 0.0,
                            "z": 15.0,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.0,
                        },
                        "gripper": {"width": 8.0},
                    },
                    "image_data": ["img0", "img1"],
                    "cameras": ["agentview", "wrist"],
                    "budget_left_pct": 100,
                },
                {"embodiment": "libero"},
            )

        async def step(self, action):
            self.received_cmds.append(action)
            res = self._steps[min(self._idx, len(self._steps) - 1)]
            self._idx += 1
            return res

        async def release(self):
            return None

        async def close(self):
            return None

    turn_cmds = {
        100: '```json\n{"tool": "move_delta", "dz": -6.0, "compliance": "soft_z", "force_limit": 15.0}\n```',
        101: '```json\n{"tool": "move_delta", "dz": 3.0, "compliance": "auto"}\n```',
        102: '```json\n{"tool": "move_delta", "dz": -6.0}\n```',
    }
    tok = _FakeTokenizer(turn_cmds)
    proc = _FakeProcessor(tok)

    step_seq = [
        (
            {
                "state": {
                    "arm": {
                        "x": 30.0,
                        "y": 0.0,
                        "z": 10.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                    "gripper": {"width": 8.0},
                },
                "image_data": ["img2", "img3"],
                "feedback": {
                    "outcome": "stopped",
                    "s0": {
                        "event": "FORCE_LIMIT_HIT",
                        "peak_force_n": 21.5,
                        "contact_axis": "+z",
                        "slip": False,
                        "residual_pos_cm": 3.0,
                    },
                },
                "budget_left_pct": 80,
                "cameras": ["agentview", "wrist"],
            },
            0.0,
            False,
            False,
            {
                "done": False,
                "success": False,
                "outcome": "stopped",
                "native_steps": 15,
                "s0_metrics": {
                    "event": "FORCE_LIMIT_HIT",
                    "peak_force_n": 21.5,
                    "force_violation": True,
                    "is_interrupt": True,
                },
            },
        ),
        (
            {
                "state": None,
                "image_data": None,
                "feedback": {"outcome": "done"},
                "budget_left_pct": 65,
                "cameras": ["agentview", "wrist"],
            },
            1.0,
            True,
            False,
            {
                "done": True,
                "success": True,
                "outcome": "done",
                "native_steps": 10,
                "s0_metrics": {
                    "event": "REACHED",
                    "peak_force_n": 2.0,
                    "force_violation": False,
                    "is_interrupt": False,
                },
            },
        ),
    ]

    # Case 1: External EnvServer advertises intent_aware via GET /health (local _env_tool_options empty!)
    fake_client = _FakeClient(
        step_seq, health_s0_mode="intent_aware", health_s0_ctrl=True
    )
    worker = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
    worker.tokenizer = tok
    worker._processor = proc
    worker._template_kwargs = {}
    worker._response_budget = 8000
    worker._max_turns = 10
    worker._max_turn_new_tokens = 1024
    worker._tokens_per_image_estimate = 64
    worker._env_tool_options = {}  # external EnvServer discovery test!
    worker._s0_safety_penalty_alpha = 0.15
    worker._s0_max_violations_for_full_penalty = 3
    worker._track_s0_metrics = True
    worker.session_proxy = _FakeSessionProxy([[100, 2], [101, 2]])
    worker._env_router = EmbodiedEnvRouter(
        {"libero": "http://fake"},
        client_factory=lambda _u, _t: fake_client,
    )

    binding = SessionBinding(group_id=1, traj_index=0, session_id="s-1")
    _, close_fields, reward = asyncio.run(
        worker.run_session_trajectory(
            binding,
            [],
            json.dumps({"env_name": "libero", "embodiment": "libero"}),
        )
    )
    assert reward == pytest.approx(0.95)
    ef = close_fields["extra_fields_train"]
    assert ef["episode_success"] == [1.0]
    assert ef["s0_peak_force_n"] == [21.5]
    assert ef["s0_force_violations"] == [1.0]
    assert ef["s0_interrupt_count"] == [1.0]
    assert ef["s0_explicit_intent_turns"] == [2.0]
    assert fake_client.received_cmds[0]["s0"]["compliance"] == "soft_z"
    assert "feedback.s0.event" in worker.session_proxy.prompts[0]

    # Case 2: Transparent mode disables s0_safety_penalty_alpha (VLM cannot see S0 feedback!)
    # while keeping extra_fields_train keys strictly identical!
    fake_trans = _FakeClient(
        step_seq, health_s0_mode="transparent", health_s0_ctrl=False
    )
    worker2 = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
    worker2.tokenizer = tok
    worker2._processor = proc
    worker2._template_kwargs = {}
    worker2._response_budget = 8000
    worker2._max_turns = 10
    worker2._max_turn_new_tokens = 1024
    worker2._tokens_per_image_estimate = 64
    worker2._env_tool_options = {}
    worker2._s0_safety_penalty_alpha = 0.15
    worker2._s0_max_violations_for_full_penalty = 3
    worker2._track_s0_metrics = True
    worker2.session_proxy = _FakeSessionProxy([[102, 2], [102, 2]])
    worker2._env_router = EmbodiedEnvRouter(
        {"libero": "http://fake"},
        client_factory=lambda _u, _t: fake_trans,
    )
    _, cf2, reward2 = asyncio.run(
        worker2.run_session_trajectory(
            binding,
            [],
            json.dumps({"env_name": "libero", "embodiment": "libero"}),
        )
    )
    assert reward2 == pytest.approx(1.0)  # no hidden penalty in transparent mode!
    assert set(cf2["extra_fields_train"].keys()) == set(ef.keys())
