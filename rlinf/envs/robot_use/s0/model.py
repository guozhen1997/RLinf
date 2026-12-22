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

"""Self-contained PyTorch inference module for S0-Base Student checkpoints (schema v2).

Binary-compatible with checkpoints produced by ``s0_mjwarp.train.distill_student``
(``student_best.pt`` / ``student_latest.pt``) so RLinf Robot-Use environments can
run the ~4.3M-parameter compliant S0 policy at >130 Hz on CPU or >500 Hz on GPU
without requiring ``mujoco_warp`` or ``warp-lang`` in the runtime environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.envs.robot_use.s0.protocol import (
    S0_COMPLIANCE_MODES,
    S0_SKILLS,
    expected_schema_contract,
)

MAX_ARMS: int = 2
MAX_ARM_DOF: int = 7
HISTORY_LEN: int = 16
PER_ARM_OBS_DIM: int = 83
PER_ARM_ACTION_DIM: int = 11
CMD_SCALAR_DIM: int = 7
NUM_INTERRUPT_FLAGS: int = 4
NUM_SKILLS: int = len(S0_SKILLS)
NUM_COMPLIANCE_MODES: int = len(S0_COMPLIANCE_MODES)
WRENCH_DAMPING_LIN: float = 0.04
WRENCH_DAMPING_ANG: float = 0.12


@dataclass(frozen=True)
class S0RobotProfile:
    """Minimal hardware descriptor needed to pack S0 83-D arm observations."""

    name: str
    num_arms: int
    arm_dof: int
    has_torque_mode: bool
    has_joint_torque_sensor: bool
    policy_rate_hz: float
    joint_lower: tuple[float, ...]
    joint_upper: tuple[float, ...]
    kp_nominal: tuple[float, ...]
    torque_limit: tuple[float, ...]
    gripper_stroke_m: float
    gripper_max_force_n: float
    ik_rot_weight: float

    def morph_descriptor(self) -> list[float]:
        mean_kp = sum(self.kp_nominal) / max(1, len(self.kp_nominal))
        mean_tau = sum(self.torque_limit) / max(1, len(self.torque_limit))
        return [
            self.arm_dof / float(MAX_ARM_DOF),
            1.0 if self.num_arms == 2 else 0.0,
            1.0 if self.has_torque_mode else 0.0,
            1.0 if self.has_joint_torque_sensor else 0.0,
            min(mean_kp / 100.0, 2.0),
            min(mean_tau / 80.0, 2.0),
            self.gripper_stroke_m / 0.10,
            self.gripper_max_force_n / 80.0,
            1000.0 / max(self.policy_rate_hz, 1.0) / 20.0,
            self.ik_rot_weight,
        ]


# Exact parity with s0_mjwarp.specs.FRANKA_SPEC & DUAL_ARX5_SPEC
FRANKA_PROFILE = S0RobotProfile(
    name="franka",
    num_arms=1,
    arm_dof=7,
    has_torque_mode=True,
    has_joint_torque_sensor=True,
    policy_rate_hz=100.0,
    joint_lower=(-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973),
    joint_upper=(2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973),
    kp_nominal=(180.0, 180.0, 160.0, 160.0, 80.0, 60.0, 40.0),
    torque_limit=(87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
    gripper_stroke_m=0.08,
    gripper_max_force_n=70.0,
    ik_rot_weight=1.0,
)

DUAL_ARX5_PROFILE = S0RobotProfile(
    name="dual_arx5",
    num_arms=2,
    arm_dof=6,
    has_torque_mode=True,
    has_joint_torque_sensor=False,
    policy_rate_hz=100.0,
    joint_lower=(-2.618, 0.0, 0.0, -1.57, -1.57, -2.094),
    joint_upper=(2.618, 3.49, 3.14, 1.57, 1.57, 2.094),
    kp_nominal=(70.0, 70.0, 70.0, 35.0, 14.0, 10.0),
    torque_limit=(24.0, 24.0, 20.0, 10.0, 5.0, 5.0),
    gripper_stroke_m=0.08,
    gripper_max_force_n=40.0,
    ik_rot_weight=0.85,
)

ROBOT_PROFILES: dict[str, S0RobotProfile] = {
    "libero": FRANKA_PROFILE,
    "franka": FRANKA_PROFILE,
    "robodojo": DUAL_ARX5_PROFILE,
    "dual_arx5": DUAL_ARX5_PROFILE,
}


@dataclass
class S0ModelConfig:
    """Architecture hyperparameters matching ``s0_mjwarp.models.s0_policy.S0ModelConfig``."""

    d_model: int = 256
    nhead: int = 8
    num_layers: int = 4
    dim_feedforward: int = 1024
    ctx_dim: int = 64
    history_len: int = HISTORY_LEN
    dropout: float = 0.0
    init_log_std: float = -0.6

    @classmethod
    def base(cls) -> "S0ModelConfig":
        return cls()

    @classmethod
    def nano(cls) -> "S0ModelConfig":
        return cls(d_model=160, nhead=4, num_layers=3, dim_feedforward=512, ctx_dim=48)


class _CommandEncoder(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.skill_emb = nn.Embedding(NUM_SKILLS, 32)
        self.comp_emb = nn.Embedding(NUM_COMPLIANCE_MODES, 16)
        self.proj = nn.Sequential(
            nn.Linear(32 + 16 + CMD_SCALAR_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        skill_id: torch.Tensor,
        compliance_id: torch.Tensor,
        cmd_scalars: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [self.skill_emb(skill_id), self.comp_emb(compliance_id), cmd_scalars],
            dim=-1,
        )
        return self.proj(x)


class _PerArmTokenizer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(PER_ARM_OBS_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, arm_obs: torch.Tensor) -> torch.Tensor:
        return self.net(arm_obs)


class _OnlineContextEncoder(nn.Module):
    """Strict left-only causal dilated Conv1D encoder matching ``s0_mjwarp`` v2.

    Uses shared per-arm projection + arm concat projection and explicit left-only
    padding (``(2*dilation, 0)``) so future timesteps never leak backward and
    weights load strictly from ``s0_mjwarp`` Stage-2/Stage-3 checkpoints.
    """

    def __init__(self, d_model: int, ctx_dim: int, history_len: int) -> None:
        super().__init__()
        self.arm_in_proj = nn.Linear(PER_ARM_OBS_DIM, d_model)
        self.in_proj = nn.Linear(d_model * MAX_ARMS, d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=1, padding=0)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=2, padding=0)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=4, padding=0)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.out = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, ctx_dim),
        )
        self.history_len = history_len

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        # obs_history: (B, H, 2, 83)
        bsz, hlen, _, _ = obs_history.shape
        arm_h = F.silu(self.arm_in_proj(obs_history))  # (B, H, 2, D)
        x = F.silu(self.in_proj(arm_h.reshape(bsz, hlen, -1)))
        h = x.transpose(1, 2)  # (B, D, H)
        for conv, norm, dil in (
            (self.conv1, self.norm1, 1),
            (self.conv2, self.norm2, 2),
            (self.conv3, self.norm3, 4),
        ):
            y = F.silu(conv(F.pad(h, (2 * dil, 0))))
            h = norm((h + y).transpose(1, 2)).transpose(1, 2)
        feat = torch.cat([h[:, :, -1], h.mean(dim=-1)], dim=-1)
        return self.out(feat)


class _S0SharedMotorCore(nn.Module):
    def __init__(self, cfg: S0ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.arm_tokenizer = _PerArmTokenizer(cfg.d_model)
        self.cmd_encoder = _CommandEncoder(cfg.d_model)
        self.ctx_proj = nn.Sequential(
            nn.Linear(cfg.ctx_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
        )
        self.token_type_emb = nn.Parameter(torch.zeros(1, 4, cfg.d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.num_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

        self.action_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, PER_ARM_ACTION_DIM),
        )
        self.action_log_std = nn.Parameter(
            torch.full((1, MAX_ARMS, PER_ARM_ACTION_DIM), cfg.init_log_std)
        )
        self.interrupt_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, NUM_INTERRUPT_FLAGS + 6),
        )

    def forward(
        self,
        obs_curr: torch.Tensor,
        z_ctx: torch.Tensor,
        skill_id: torch.Tensor,
        compliance_id: torch.Tensor,
        cmd_scalars: torch.Tensor,
        arm_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cmd_tok = self.cmd_encoder(skill_id, compliance_id, cmd_scalars).unsqueeze(1)
        ctx_tok = self.ctx_proj(z_ctx).unsqueeze(1)
        arm_toks = self.arm_tokenizer(obs_curr)
        tokens = torch.cat([cmd_tok, ctx_tok, arm_toks], dim=1) + self.token_type_emb

        bsz = obs_curr.shape[0]
        always_valid = torch.zeros((bsz, 2), dtype=torch.bool, device=obs_curr.device)
        pad_mask = torch.cat([always_valid, ~arm_valid], dim=1)

        out = self.final_norm(self.transformer(tokens, src_key_padding_mask=pad_mask))
        arm_out = out[:, 2:, :]
        mask_f = arm_valid.unsqueeze(-1).float()
        raw_action_mean = self.action_head(arm_out).clamp(-4.0, 4.0) * mask_f
        action_mean = torch.tanh(raw_action_mean) * mask_f

        diag = self.interrupt_head(arm_out)
        interrupt_logits = diag[..., :NUM_INTERRUPT_FLAGS]
        wrench_hat = diag[..., NUM_INTERRUPT_FLAGS:] * mask_f
        return {
            "raw_action_mean": raw_action_mean,
            "action_mean": action_mean,
            "interrupt_logits": interrupt_logits,
            "wrench_hat": wrench_hat,
        }


class S0BaseStudentPolicy(nn.Module):
    """Deployable S0-Base Student (~4.3M params, arm-factorized Transformer + causal RMA)."""

    def __init__(self, cfg: S0ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or S0ModelConfig.base()
        self.context_encoder = _OnlineContextEncoder(
            d_model=self.cfg.d_model,
            ctx_dim=self.cfg.ctx_dim,
            history_len=self.cfg.history_len,
        )
        self.core = _S0SharedMotorCore(self.cfg)

    def forward(
        self,
        obs_history: torch.Tensor,
        skill_id: torch.Tensor,
        compliance_id: torch.Tensor,
        cmd_scalars: torch.Tensor,
        arm_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_hat = self.context_encoder(obs_history)
        obs_curr = obs_history[:, -1]
        out = self.core(
            obs_curr, z_hat, skill_id, compliance_id, cmd_scalars, arm_valid
        )
        out["z_ctx"] = z_hat
        return out

    @torch.inference_mode()
    def act_deterministic(
        self,
        obs_history: torch.Tensor,
        skill_id: torch.Tensor,
        compliance_id: torch.Tensor,
        cmd_scalars: torch.Tensor,
        arm_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(obs_history, skill_id, compliance_id, cmd_scalars, arm_valid)
        return {
            "action": out["action_mean"],
            "interrupt_probs": torch.sigmoid(out["interrupt_logits"]),
            "wrench_hat": out["wrench_hat"],
            "z_ctx": out["z_ctx"],
        }


def validate_s0_checkpoint_schema(
    ckpt: dict[str, Any],
    *,
    ckpt_path: str = "<memory>",
    allow_legacy: bool = False,
) -> None:
    """Strictly verify checkpoint schema contract against RLinf S0 runtime contract."""
    expected = expected_schema_contract()
    got = ckpt.get("schema_contract")
    if got is None:
        if allow_legacy:
            return
        raise ValueError(
            f"S0 checkpoint {ckpt_path!r} is missing 'schema_contract' (expected "
            f"schema_version={expected['schema_version']}). Re-train with s0_mjwarp v2+ "
            "or pass allow_legacy=True explicitly."
        )
    for key, exp_val in expected.items():
        if got.get(key) != exp_val:
            raise ValueError(
                f"S0 checkpoint {ckpt_path!r} schema mismatch on {key!r}: "
                f"checkpoint={got.get(key)!r} != runtime={exp_val!r}."
            )


def load_s0_student_checkpoint(
    ckpt_path: str,
    *,
    device: str = "cpu",
    allow_legacy: bool = False,
) -> S0BaseStudentPolicy:
    """Load an ``s0_mjwarp`` Student checkpoint with strict schema & weight validation."""
    ckpt: dict[str, Any] = torch.load(
        ckpt_path, map_location=device, weights_only=False
    )
    validate_s0_checkpoint_schema(ckpt, ckpt_path=ckpt_path, allow_legacy=allow_legacy)
    raw_cfg = ckpt.get("cfg") or ckpt.get("model_cfg") or {}
    cfg = (
        S0ModelConfig(**raw_cfg) if isinstance(raw_cfg, dict) else S0ModelConfig.base()
    )
    state_dict = ckpt.get("model_state") or ckpt.get("state_dict")
    if state_dict is None:
        raise KeyError(
            f"S0 checkpoint {ckpt_path!r} missing 'model_state' / 'state_dict'; "
            f"keys={sorted(ckpt.keys())}"
        )
    policy = S0BaseStudentPolicy(cfg).to(device)
    policy.load_state_dict(state_dict, strict=True)
    policy.eval()
    return policy


def rotmat_to_6d_np(rot: np.ndarray) -> np.ndarray:
    """Return 6-D continuous rotation representation (first two columns concatenated)."""
    return np.concatenate([rot[:, 0], rot[:, 1]], axis=0).astype(np.float32)


def rotvec_to_rotmat_np(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues formula converting 3-D axis-angle vector into a 3x3 rotation matrix."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis = rotvec / angle
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(angle) * K
        + (1.0 - np.cos(angle)) * (K @ K)
    )


def estimate_eef_wrench_np(
    J: np.ndarray,
    tau_ext: np.ndarray,
    *,
    damping_lin: float = WRENCH_DAMPING_LIN,
    damping_ang: float = WRENCH_DAMPING_ANG,
) -> np.ndarray:
    """Damped pseudoinverse reaction wrench ``F_env_on_eef = (J J^T + diag(λ^2))^-1 J tau_ext``."""
    reg = np.diag([damping_lin**2] * 3 + [damping_ang**2] * 3)
    return np.linalg.solve(J @ J.T + reg, J @ tau_ext)
