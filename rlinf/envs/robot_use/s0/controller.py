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

"""System-0 (S0) compliant motion controller for LIBERO Robot-Use environments (schema v2).

Parity guarantees with ``s0_mjwarp`` v2 training:
- Canonical EEF frame: robosuite ``gripper0_grip_site`` has local ``+Z`` outward along
  the gripper approach axis, matching ``s0_mjwarp`` v2 exactly.
- Positive reaction wrench ``F_env_on_eef`` estimated from ``+qfrc_constraint`` with
  separate linear/angular Tikhonov damping (0.04 / 0.12) and rotated into EEF local
  frame before packing into the 83-D observation.
- Deployable disturbance torque ``tau_dist = qfrc_actuator - qfrc_bias``, damped-IK
  Cartesian tracking lag proxy (never ``-qd * dt``), signed gripper velocity, and
  control-rate-adjusted contact latch decay (20 Hz -> 100 Hz equivalent).
- Exact SO(3) local-frame anisotropic scaling ``R @ (scale_l * (R^T @ raw_pos))`` and
  preservation of ``MotionController._decouple`` in free-space ``auto`` mode.
- Force-normal back-off strictly along ``+F_env_on_eef`` (works even on ``set_gripper``
  when ``pos_err == 0``) with signed ``contact_axis`` (``"+z"`` / ``"-z"`` / ...).
- Anti-reward-hack: ``force_violation`` is always graded against the fixed hardware
  ceiling ``runtime.default_force_limit_n``, never VLM-chosen ``intent.force_limit_n``.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

import numpy as np

from rlinf.envs.robot_use.s0.protocol import (
    DEFAULT_FORCE_LIMIT_N,
    S0Intent,
    S0StepFeedback,
    infer_s0_intent,
    normalize_s0_mode,
)
from rlinf.envs.robot_use.s0.telemetry import S0TelemetryRecorder

logger = logging.getLogger(__name__)

DP_RES_SCALE_M: float = 0.045
DROT_RES_SCALE_RAD: float = 0.20


def _unwrap_index(raw: Any) -> int:
    if isinstance(raw, dict):
        return int(next(iter(raw.values())))
    if isinstance(raw, (list, tuple, np.ndarray)):
        return int(raw[0])
    return int(raw)


def _unwrap_index_array(raw: Any) -> np.ndarray:
    if isinstance(raw, dict):
        raw = next(iter(raw.values()))
    return np.asarray(raw, dtype=int)


def _compute_revolute_jacobian_np(
    eef_pos: np.ndarray,
    xanchor: np.ndarray,
    xaxis: np.ndarray,
) -> np.ndarray:
    """Analytical 6xN geometric Jacobian for revolute joints in world frame."""
    r = eef_pos[None, :] - xanchor  # (N, 3)
    j_lin = np.cross(xaxis, r)  # (N, 3)
    J = np.zeros((6, xaxis.shape[0]), dtype=np.float64)
    J[:3, :] = j_lin.T
    J[3:, :] = xaxis.T
    return J


def _signed_contact_axis(wrench_f_world: np.ndarray) -> str:
    """Return signed dominant axis (e.g. '+z', '-x') of reaction force F_env_on_eef."""
    idx = int(np.argmax(np.abs(wrench_f_world)))
    sign = "+" if float(wrench_f_world[idx]) >= 0.0 else "-"
    return f"{sign}{('x', 'y', 'z')[idx]}"


class S0LiberoRuntime:
    """Persistent S0 runtime hosted inside one LIBERO slot process."""

    def __init__(
        self,
        *,
        mode: str = "transparent",
        checkpoint_path: str | None = None,
        device: str = "cpu",
        default_force_limit_n: float = DEFAULT_FORCE_LIMIT_N["libero"],
        telemetry_path: str | None = None,
        telemetry_record_all: bool = False,
        allow_legacy_checkpoint: bool = False,
    ) -> None:
        self.mode = normalize_s0_mode(mode)
        self.checkpoint_path = checkpoint_path
        self.device = str(device)
        self.default_force_limit_n = float(default_force_limit_n)
        self._allow_legacy_checkpoint = bool(allow_legacy_checkpoint)
        self.telemetry: S0TelemetryRecorder | None = (
            S0TelemetryRecorder(telemetry_path, record_all=telemetry_record_all)
            if telemetry_path
            else None
        )

        self._policy: Any = None
        self._profile: Any = None
        self._q_mid: np.ndarray | None = None
        self._q_span: np.ndarray | None = None
        self._tau_lim: np.ndarray | None = None
        self._morph_desc: np.ndarray | None = None
        self._history: deque[np.ndarray] = deque(maxlen=16)
        self._prev_action: np.ndarray = np.zeros((2, 11), dtype=np.float32)
        self._contact_latch: float = 0.0

        if self.mode != "off":
            self._init_profile()
            if self.checkpoint_path:
                self._load_policy()
            else:
                logger.warning(
                    "S0LiberoRuntime initialized with s0_mode=%r and s0_checkpoint_path=None; "
                    "running analytical classical-compliant fallback (NO neural S0 policy loaded).",
                    self.mode,
                )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def expose_s0_feedback(self) -> bool:
        return self.mode == "intent_aware"

    def _init_profile(self) -> None:
        from rlinf.envs.robot_use.s0.model import FRANKA_PROFILE

        self._profile = FRANKA_PROFILE
        q_lo = np.asarray(FRANKA_PROFILE.joint_lower, dtype=np.float32)
        q_hi = np.asarray(FRANKA_PROFILE.joint_upper, dtype=np.float32)
        self._q_mid = 0.5 * (q_lo + q_hi)
        self._q_span = np.maximum(q_hi - q_lo, 1e-3)
        self._tau_lim = np.asarray(FRANKA_PROFILE.torque_limit, dtype=np.float32)
        self._morph_desc = np.asarray(
            FRANKA_PROFILE.morph_descriptor(), dtype=np.float32
        )

    def _load_policy(self) -> None:
        from rlinf.envs.robot_use.s0.model import load_s0_student_checkpoint

        assert self.checkpoint_path is not None
        self._policy = load_s0_student_checkpoint(
            self.checkpoint_path,
            device=self.device,
            allow_legacy=self._allow_legacy_checkpoint,
        )

    def reset_episode(self) -> None:
        """Reset per-episode proprioceptive history, previous action, and contact latch."""
        self._history.clear()
        self._prev_action.fill(0.0)
        self._contact_latch = 0.0

    def reset_turn(self) -> None:
        """Reset macro-turn contact latch & history so prior contact never bleeds into a new VLM turn."""
        self._history.clear()
        self._prev_action.fill(0.0)
        self._contact_latch = 0.0

    def infer_step(
        self,
        *,
        q: np.ndarray,
        qd: np.ndarray,
        tau_dist: np.ndarray,
        eef_pos: np.ndarray,
        eef_rot: np.ndarray,
        eef_lin_vel: np.ndarray,
        eef_ang_vel: np.ndarray,
        wrench: np.ndarray,
        grip_pos: float,
        grip_vel: float,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        target_grip: float,
        intent: S0Intent,
        J: np.ndarray | None = None,
        control_dt_s: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run one S0 policy forward pass (or classical-compliant fallback if no checkpoint).

        Args:
            tau_dist: Deployable motor disturbance torque ``qfrc_actuator - qfrc_bias``.
            wrench: World-frame 6D reaction wrench ``F_env_on_eef`` (pointing AWAY from obstacle);
                rotated into canonical EEF local frame internally before policy inference.
            control_dt_s: Outer step period (0.05s at 20Hz robosuite vs 0.01s at 100Hz training)
                used to scale contact-latch decay accurately.

        Returns:
            ``(dp_res_local, drot_res_local, alpha_stiff_local, interrupt_probs)``.
        """
        f_n = float(np.linalg.norm(wrench[:3]))
        # Scale 100Hz latch decay (0.96 per 10ms) to actual control period
        latch_decay = 0.96 ** max(float(control_dt_s) / 0.01, 0.25)
        g_inst = 0.0 if f_n < 1.0 else 1.0 / (1.0 + math.exp(-(f_n - 1.5) / 0.5))
        g_val = max(g_inst, self._contact_latch * latch_decay)
        self._contact_latch = g_val
        g_stiff = max(g_val, 0.0 if intent.compliance in ("auto", "stiff") else 1.0)

        if self._policy is None:
            alpha_l = np.ones(3, dtype=np.float64)
            if intent.compliance == "soft_z":
                alpha_l = np.array([1.0, 1.0, 0.25], dtype=np.float64)
            elif intent.compliance == "compliant_xy":
                alpha_l = np.array([0.30, 0.30, 0.90], dtype=np.float64)
            elif intent.compliance == "full_soft":
                alpha_l = np.array([0.35, 0.35, 0.35], dtype=np.float64)
            alpha_eff = (1.0 - g_stiff) * 1.0 + g_stiff * alpha_l
            return (
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                alpha_eff,
                np.zeros(4, dtype=np.float64),
            )

        import torch

        from rlinf.envs.robot_use.s0.model import (
            CMD_SCALAR_DIM,
            HISTORY_LEN,
            MAX_ARMS,
            PER_ARM_OBS_DIM,
            rotmat_to_6d_np,
        )

        assert self._profile is not None
        assert self._q_mid is not None and self._q_span is not None
        assert self._tau_lim is not None and self._morph_desc is not None

        Rt = eef_rot.T
        pos_err_w = target_pos - eef_pos
        pos_err_l = np.clip(Rt @ pos_err_w, -1.0, 1.0).astype(np.float32)
        rot_err_6d = rotmat_to_6d_np(Rt @ target_rot)
        lin_v_l = np.clip(Rt @ eef_lin_vel, -3.0, 3.0).astype(np.float32)
        ang_v_l = np.clip(Rt @ eef_ang_vel, -3.0, 3.0).astype(np.float32)
        stroke = max(self._profile.gripper_stroke_m, 1e-3)
        grip_norm = np.array([grip_pos / stroke], dtype=np.float32)
        grip_v = np.clip([grip_vel / 0.2], -3.0, 3.0).astype(np.float32)
        grip_err = np.array([(target_grip - grip_pos) / stroke], dtype=np.float32)

        q_f = q.astype(np.float32)
        qd_f = qd.astype(np.float32)
        q_norm = 2.0 * (q_f - self._q_mid) / self._q_span
        qd_norm = np.clip(qd_f / 3.0, -3.0, 3.0)
        dof_mask = np.ones(7, dtype=np.float32)

        # Damped-IK joint tracking lag proxy (positive when stalled short of target, ~0 at goal!)
        if J is not None:
            Jp = J[:3, :]
            step_p = np.clip(pos_err_w, -0.045, 0.045)
            dq_lag = Jp.T @ np.linalg.solve(Jp @ Jp.T + 0.04 * np.eye(3), step_p)
            lag_norm = np.clip(dq_lag.astype(np.float32) / 0.15, -3.0, 3.0)
        else:
            lag_norm = np.zeros(7, dtype=np.float32)

        tau_norm = np.clip(tau_dist.astype(np.float32) / self._tau_lim, -2.5, 2.5)
        # Rotate reaction wrench into canonical EEF LOCAL frame (matching s0_mjwarp v2!)
        wr_local = np.concatenate([Rt @ wrench[:3], Rt @ wrench[3:6]], axis=0)
        ft_norm = np.clip(wr_local.astype(np.float32) / 20.0, -3.0, 3.0)
        has_ft = np.array([1.0], dtype=np.float32)
        valid_f = np.array([1.0], dtype=np.float32)
        side_f = np.array([-1.0], dtype=np.float32)

        obs_step = np.zeros((MAX_ARMS, PER_ARM_OBS_DIM), dtype=np.float32)
        obs_step[0] = np.concatenate(
            [
                pos_err_l,
                rot_err_6d,
                lin_v_l,
                ang_v_l,
                grip_norm,
                grip_v,
                grip_err,
                q_norm,
                qd_norm,
                dof_mask,
                lag_norm,
                tau_norm,
                ft_norm,
                has_ft,
                self._prev_action[0],
                self._morph_desc,
                valid_f,
                side_f,
            ],
            axis=0,
        )
        if not self._history:
            for _ in range(HISTORY_LEN):
                self._history.append(obs_step.copy())
        else:
            self._history.append(obs_step)

        hist_np = np.stack(list(self._history), axis=0)[None, ...]  # (1, 16, 2, 83)
        hist_t = torch.from_numpy(hist_np).to(self.device)
        skill_t = torch.tensor([intent.skill_id], dtype=torch.long, device=self.device)
        comp_t = torch.tensor(
            [intent.compliance_id], dtype=torch.long, device=self.device
        )
        cmd_sc = torch.zeros(
            (1, CMD_SCALAR_DIM), dtype=torch.float32, device=self.device
        )
        cmd_sc[0, 0] = intent.force_limit_n / 50.0
        arm_valid = torch.tensor([[True, False]], dtype=torch.bool, device=self.device)

        out = self._policy.act_deterministic(hist_t, skill_t, comp_t, cmd_sc, arm_valid)
        act_np = out["action"][0].detach().cpu().numpy()  # (2, 11)
        probs_np = out["interrupt_probs"][0, 0].detach().cpu().numpy()  # (4,)
        self._prev_action = act_np.astype(np.float32)

        dp_local = g_val * act_np[0, 0:3].astype(np.float64) * DP_RES_SCALE_M
        drot_local = g_val * act_np[0, 3:6].astype(np.float64) * DROT_RES_SCALE_RAD
        alpha_raw = 0.15 + 0.85 * 0.5 * (act_np[0, 6:9].astype(np.float64) + 1.0)
        alpha_eff = (1.0 - g_stiff) * 1.0 + g_stiff * np.clip(alpha_raw, 0.15, 1.0)
        return dp_local, drot_local, alpha_eff, probs_np


def _read_franka_contact_state(scene: Any) -> dict[str, Any]:
    """Read Franka joint kinematics, deployable disturbance torque & reaction wrench from robosuite."""
    from rlinf.envs.robot_use.s0.model import estimate_eef_wrench_np

    sim = scene.sim
    robot = scene.robots[0]
    j_ids = _unwrap_index_array(robot._ref_joint_indexes)
    q_ids = _unwrap_index_array(robot._ref_joint_pos_indexes)
    v_ids = _unwrap_index_array(robot._ref_joint_vel_indexes)
    grip_q_ids = _unwrap_index_array(robot._ref_gripper_joint_pos_indexes)
    grip_v_ids = _unwrap_index_array(robot._ref_gripper_joint_vel_indexes)
    eef_site = _unwrap_index(robot.eef_site_id)

    q = np.asarray(sim.data.qpos[q_ids], dtype=np.float64)
    qd = np.asarray(sim.data.qvel[v_ids], dtype=np.float64)
    tau_c = np.asarray(sim.data.qfrc_constraint[v_ids], dtype=np.float64)
    tau_b = np.asarray(sim.data.qfrc_bias[v_ids], dtype=np.float64)
    tau_act = np.asarray(sim.data.qfrc_actuator[v_ids], dtype=np.float64)
    tau_dist = tau_act - tau_b
    eef_pos = np.asarray(sim.data.site_xpos[eef_site], dtype=np.float64)
    eef_rot = np.asarray(sim.data.site_xmat[eef_site], dtype=np.float64).reshape(3, 3)

    xanchor = np.asarray(sim.data.xanchor[j_ids], dtype=np.float64)
    xaxis = np.asarray(sim.data.xaxis[j_ids], dtype=np.float64)
    J = _compute_revolute_jacobian_np(eef_pos, xanchor, xaxis)
    twist = J @ qd
    # +tau_c -> reaction wrench F_env_on_eef pointing AWAY from contact surface!
    wrench = estimate_eef_wrench_np(J, tau_c)
    grip_q = sim.data.qpos[grip_q_ids]
    grip_v = sim.data.qvel[grip_v_ids]
    grip_pos = float(np.abs(grip_q).sum())
    # Signed opening velocity (+ = opening, - = closing) matching Panda opposite finger axes
    grip_vel = float(grip_v[0] - grip_v[1]) if len(grip_v) >= 2 else float(grip_v.sum())
    return {
        "q": q,
        "qd": qd,
        "J": J,
        "tau_c": tau_c,
        "tau_dist": tau_dist,
        "eef_pos": eef_pos,
        "eef_rot": eef_rot,
        "eef_lin_vel": twist[:3],
        "eef_ang_vel": twist[3:],
        "wrench": wrench,
        "grip_pos": grip_pos,
        "grip_vel": grip_vel,
    }


def _snapshot_sim_state(scene: Any) -> dict[str, list[float]]:
    """Capture compact replayable simulator state (qpos, qvel) for flywheel telemetry."""
    sim = scene.sim
    return {
        "qpos": [round(float(x), 5) for x in sim.data.qpos],
        "qvel": [round(float(x), 5) for x in sim.data.qvel],
    }


def execute_libero_s0_command(
    scene: Any,
    observation: dict[str, np.ndarray],
    cmd: dict[str, Any],
    *,
    native_budget: int,
    prev_state: dict[str, dict[str, float]],
    runtime: S0LiberoRuntime,
    task_meta: dict[str, Any] | None = None,
) -> tuple[
    dict[str, np.ndarray],
    list[list[float]],
    list[float],
    bool,
    str,
    S0StepFeedback,
    S0Intent,
]:
    """Execute one PR 1883 motion command on LIBERO with S0 compliant control & CBF arrest."""
    import robosuite.utils.transform_utils as transform

    from rlinf.envs.robot_use.libero.controller import (
        DECOUPLE_JOINT_MARGIN_RAD,
        DECOUPLE_ROT_ERR_RAD,
        MAX_ACTION_STEP_N,
        MotionController,
        pd_offsets,
    )
    from rlinf.envs.robot_use.s0.model import rotvec_to_rotmat_np

    # Clear previous turn's contact latch & history so free-space turns start cleanly!
    runtime.reset_turn()
    init_sim_state = (
        _snapshot_sim_state(scene) if runtime.telemetry is not None else None
    )
    control_freq = float(getattr(scene, "control_freq", 20.0) or 20.0)
    control_dt_s = 1.0 / max(control_freq, 1.0)

    intent = infer_s0_intent(
        cmd,
        current_state=prev_state,
        embodiment="libero",
        default_force_limit_n=runtime.default_force_limit_n,
    )
    controller = MotionController(scene, observation, cmd)
    orig_target_pos = controller.pos_target.copy()
    target_grip_m = (
        0.08
        if controller.opening_target == 1.0
        else (0.0 if controller.opening_target == -1.0 else controller.gap)
    )

    actions: list[list[float]] = []
    rewards: list[float] = []
    peak_force = 0.0
    contact_axis = "none"
    slip_seen = False
    force_viol_count = 0
    jam_count = 0
    s0_event = "RUNNING"
    outcome = "timeout"
    done = False

    steps = min(MAX_ACTION_STEP_N, max(int(native_budget), 0))
    for step_idx in range(1, steps + 1):
        st = _read_franka_contact_state(scene)
        wr = st["wrench"][:3]  # F_env_on_eef pointing AWAY from obstacle!
        f_n = float(np.linalg.norm(wr))
        if f_n > peak_force:
            peak_force = f_n
        if f_n > 2.0:
            contact_axis = _signed_contact_axis(wr)

        # Always track controller.pos_target / quat_target so ActionProgress.is_stopping syncs cleanly!
        curr_target_pos = controller.pos_target.copy()
        curr_target_rot = transform.quat2mat(controller.quat_target)

        dp_l, drot_l, alpha_l, int_probs = runtime.infer_step(
            q=st["q"],
            qd=st["qd"],
            tau_dist=st["tau_dist"],
            eef_pos=st["eef_pos"],
            eef_rot=st["eef_rot"],
            eef_lin_vel=st["eef_lin_vel"],
            eef_ang_vel=st["eef_ang_vel"],
            wrench=st["wrench"],
            grip_pos=st["grip_pos"],
            grip_vel=st["grip_vel"],
            target_pos=curr_target_pos,
            target_rot=curr_target_rot,
            target_grip=target_grip_m,
            intent=intent,
            J=st["J"],
            control_dt_s=control_dt_s,
        )
        if f_n > 0.5 and float(int_probs[3]) > 0.65:
            slip_seen = True

        eef_r = st["eef_rot"]
        dp_w = eef_r @ dp_l
        drot_w = eef_r @ drot_l

        eff_pos = curr_target_pos + dp_w
        eff_rot = rotvec_to_rotmat_np(drot_w) @ curr_target_rot
        eff_quat = transform.mat2quat(eff_rot)

        rot_diff = transform.quat_multiply(
            eff_quat, transform.quat_inverse(controller.quat)
        )
        if rot_diff[3] < 0.0:
            rot_diff = -rot_diff
        rot_err = transform.quat2axisangle(rot_diff)
        pos_err = eff_pos - controller.pos

        if f_n > 0.85 * intent.force_limit_n:
            # Force-normal back-off strictly along +wr (F_env_on_eef points AWAY from obstacle!).
            # Works reliably even on set_gripper when pos_err == 0!
            n_hat = wr / max(f_n, 1e-4)
            back_off = n_hat * 0.012
            osc_pos = np.clip(back_off / 0.025, -0.45, 0.45)
            osc_rot = np.zeros(3, dtype=np.float64)
            arm_offsets = np.concatenate([osc_pos, osc_rot])
            if f_n > intent.force_limit_n:
                force_viol_count += 1
        else:
            raw_offsets = pd_offsets(
                pos_err, rot_err, controller.vel, controller.ang_vel
            )
            # In free-space auto/stiff mode, preserve MotionController's exact decoupling!
            if (
                intent.compliance in ("auto", "stiff")
                and f_n < 1.0
                and np.linalg.norm(rot_err) <= DECOUPLE_ROT_ERR_RAD
                and controller._joint_margin() >= DECOUPLE_JOINT_MARGIN_RAD
            ):
                arm_offsets = controller._decouple(raw_offsets)
            else:
                # Exact SO(3) local-frame anisotropic stiffness scaling:
                # R @ (step_scale_local * (R^T @ raw_pos)) — leaves non-guarded axes at 100% authority!
                step_scale_l = 0.25 + 0.75 * np.clip(alpha_l, 0.15, 1.0)
                pos_off_l = eef_r.T @ raw_offsets[:3]
                pos_off_w = eef_r @ (pos_off_l * step_scale_l)
                atten = float(
                    np.clip(
                        1.0
                        - max(0.0, f_n - 0.5 * intent.force_limit_n)
                        / max(0.5 * intent.force_limit_n, 1.0),
                        0.15,
                        1.0,
                    )
                )
                osc_pos = np.clip(pos_off_w * atten, -1.0, 1.0)
                osc_rot = np.clip(raw_offsets[3:] * atten, -1.0, 1.0)
                arm_offsets = np.concatenate([osc_pos, osc_rot])

        native = np.concatenate([arm_offsets, [controller._grip_direction()]])
        controller.observation, reward, task_done, _info = scene.step(native)
        actions.append(native.tolist())
        rewards.append(float(reward))

        if task_done:
            done = True
            outcome = "done"
            s0_event = "REACHED"
            break

        # Early physical safety interrupt on force ceiling hit: unload 1 step along +n_hat
        if force_viol_count >= 1 and step_idx >= 3 and f_n > intent.force_limit_n:
            if len(actions) < steps:
                unload = np.concatenate([arm_offsets, [0.0]])
                controller.observation, r_u, td_u, _ = scene.step(unload)
                actions.append(unload.tolist())
                rewards.append(float(r_u))
                if td_u:
                    done = True
                    outcome = "done"
                    s0_event = "REACHED"
                    break
            runtime._contact_latch = 0.0
            outcome = "stopped"
            s0_event = "FORCE_LIMIT_HIT"
            break
        if float(int_probs[2]) > 0.70 and f_n > 0.8 * intent.force_limit_n:
            jam_count += 1
            if jam_count >= 5:
                outcome = "stopped"
                s0_event = "JAMMED_RECOVERY"
                break
        else:
            jam_count = 0

        # Avoid premature ActionProgress stall termination while actively yielding in compliant mode
        if f_n > 0.5 * intent.force_limit_n and intent.compliance not in (
            "auto",
            "stiff",
        ):
            controller.progress.stall_step_n = min(controller.progress.stall_step_n, 3)
            controller.progress.slow_stall_step_n = 0

        step_out = controller._step_outcome()
        if step_out is not None:
            outcome = step_out
            if step_out == "reached":
                s0_event = "REACHED"
            elif peak_force > intent.force_limit_n:
                s0_event = "FORCE_LIMIT_HIT"
            elif peak_force > 2.5:
                s0_event = "CONTACT_DETECTED"
            else:
                # Never emit contradictory outcome="stopped" + s0.event="REACHED"
                s0_event = "JAMMED_RECOVERY"
            break
    else:
        done = len(actions) >= int(native_budget)
        outcome = "budget" if done else "timeout"

    if s0_event == "RUNNING":
        if peak_force > intent.force_limit_n:
            s0_event = "FORCE_LIMIT_HIT"
        elif slip_seen:
            s0_event = "SLIP_DETECTED"
        elif peak_force > 2.5:
            s0_event = "CONTACT_DETECTED"
        else:
            s0_event = "REACHED" if outcome == "reached" else "RUNNING"

    st_end = _read_franka_contact_state(scene)
    res_pos_cm = 100.0 * float(np.linalg.norm(st_end["eef_pos"] - orig_target_pos))
    # Anti-reward-hack: ALWAYS grade force_violation against the fixed hardware ceiling!
    hw_ceiling = runtime.default_force_limit_n
    s0_fb = S0StepFeedback(
        event=s0_event,
        peak_force_n=peak_force,
        contact_axis=contact_axis,
        slip_detected=slip_seen,
        residual_pos_cm=res_pos_cm,
        force_violation=(peak_force > hw_ceiling),
        steps_executed=len(actions),
        skill=intent.skill,
        compliance=intent.compliance,
        force_limit_n=intent.force_limit_n,
        hardware_force_ceiling_n=hw_ceiling,
    )

    if runtime.telemetry is not None:
        from rlinf.envs.robot_use.libero.controller import (
            _round_state,
            measure_quantities,
        )

        curr_state = _round_state(measure_quantities(scene, controller.observation))
        runtime.telemetry.record(
            embodiment="libero",
            cmd=cmd,
            intent=intent,
            feedback=s0_fb,
            prev_state=prev_state,
            curr_state=curr_state,
            task_meta=task_meta,
            sim_state=init_sim_state,
        )

    return controller.observation, actions, rewards, done, outcome, s0_fb, intent
