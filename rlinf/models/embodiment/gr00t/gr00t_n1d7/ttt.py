# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Algorithm core for the recurrent fast-weight engine used by RoboTTT.

This module is model-agnostic: it implements the differentiable mini-batch
TTT-MLP and the functional recurrent state.

Key fixes over the initial snapshot:
* Optional FP32 pre-norm (``use_pre_norm=True``) before Q/K/V/LR projections to
  stabilize deep residual streams and long-horizon inner updates.
* Compact RoPE anchor stride (``compact_active_positions=True``) so active
  prefix tokens (e.g. 33) do not advance RoPE by the padded tensor width (57).
* Optional elastic fast-weight decay toward the learned initial weights
  (``fast_weight_decay``) to bound drift on ultra-long rollouts.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FastState(NamedTuple):
    w1: Tensor
    b1: Tensor
    w2: Tensor
    b2: Tensor

    def detach(self) -> "FastState":
        return FastState(*(x.detach() for x in self))

    def reorder(self, indices: Tensor) -> "FastState":
        return FastState(*(x.index_select(0, indices.to(x.device)) for x in self))


class TTTMemory(NamedTuple):
    layers: tuple[FastState, ...]
    position: Tensor  # Number of real anchors consumed per environment.

    def detach(self) -> "TTTMemory":
        return TTTMemory(tuple(x.detach() for x in self.layers), self.position.detach())

    def reset(self, initial: "TTTMemory", mask: Tensor) -> "TTTMemory":
        """Restore selected environments without touching their neighbors."""
        if len(initial.layers) != len(self.layers):
            raise ValueError("Memory layer counts differ")
        return TTTMemory(
            tuple(choose_rows(a, b, mask) for a, b in zip(self.layers, initial.layers)),
            torch.where(mask, initial.position, self.position),
        )

    def reorder(self, indices: Tensor) -> "TTTMemory":
        return TTTMemory(
            tuple(x.reorder(indices) for x in self.layers),
            self.position.index_select(0, indices.to(self.position.device)),
        )


def memory_state_rms(memory: TTTMemory | None) -> float:
    """Compute detached RMS magnitude of all fast-weight tensors with a single sync."""
    if memory is None or not memory.layers:
        return 0.0
    tensors = [tensor.detach() for layer in memory.layers for tensor in layer]
    numel = sum(tensor.numel() for tensor in tensors)
    if numel == 0:
        return 0.0
    norms = torch._foreach_norm(tensors)
    sq_sum = torch.stack([n.float().square() for n in norms]).sum()
    return float((sq_sum / numel).sqrt().item())


@dataclass(frozen=True)
class TTTConfig:
    hidden_size: int = 1536
    num_heads: int = 32
    mlp_ratio: int = 4
    tokens_per_anchor: int = 57
    base_lr: float = 0.1
    gate_init: float = 0.001
    o_proj_std: float = 0.02
    rope_theta: float = 10000.0
    position_mode: str = "flattened"
    compile_inner: bool = False
    use_pre_norm: bool = False
    compact_active_positions: bool = False
    fast_weight_decay: float = 0.0

    def __post_init__(self):
        if self.hidden_size % (2 * self.num_heads):
            raise ValueError("RoPE requires an even integral head dimension")
        if self.position_mode not in {"flattened", "shared_temporal", "slot_only"}:
            raise ValueError(f"Unknown position mode: {self.position_mode}")
        if self.tokens_per_anchor < 1 or self.mlp_ratio < 1 or self.base_lr <= 0:
            raise ValueError("Invalid TTT dimensions or learning rate")
        if not 0.0 <= self.fast_weight_decay < 1.0:
            raise ValueError("fast_weight_decay must be in [0, 1)")


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
    centered = x - x.mean(-1, keepdim=True)
    normalized = centered * (centered.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    return normalized * gamma + beta


def reconstruction_grad(
    x: Tensor, target: Tensor, gamma: Tensor, beta: Tensor
) -> Tensor:
    """Analytic gradient of half summed squared LN reconstruction error.

    No tensors are detached: outer differentiation includes the inner Hessian.
    """
    centered = x - x.mean(-1, keepdim=True)
    inv_std = (centered.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    normalized = centered * inv_std
    grad = (normalized * gamma + beta - target) * gamma
    return inv_std * (
        grad
        - grad.mean(-1, keepdim=True)
        - normalized * (grad * normalized).mean(-1, keepdim=True)
    )


def gelu_grad(x: Tensor) -> Tensor:
    """Derivative of the official tanh-approximate GELU."""
    c = (2.0 / torch.pi) ** 0.5
    t = torch.tanh(c * (x + 0.044715 * x.pow(3)))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t.square()) * c * (1 + 0.134145 * x.square())


def dual_update(
    state: FastState,
    q: Tensor,
    k: Tensor,
    target: Tensor,
    eta: Tensor,
    gamma: Tensor,
    beta: Tensor,
) -> tuple[Tensor, FastState]:
    """One anchor; tensors [B,H,M,D], eta [B,H,M,M]."""
    w1, b1, w2, b2 = state
    z1 = k @ w1 + b1
    hidden = F.gelu(z1, approximate="tanh")
    z2 = hidden @ w2 + b2
    g2 = reconstruction_grad(z2, target, gamma, beta)
    g1 = (g2 @ w2.transpose(-1, -2)) * gelu_grad(z1)
    causal_eta = eta.tril()
    qz1 = q @ w1 + b1 - (eta * (q @ k.transpose(-1, -2)).tril()) @ g1 - causal_eta @ g1
    qhidden = F.gelu(qz1, approximate="tanh")
    qz2 = (
        qhidden @ w2
        + b2
        - (eta * (qhidden @ hidden.transpose(-1, -2)).tril()) @ g2
        - causal_eta @ g2
    )
    last = eta[..., -1, :, None]
    candidate = FastState(
        w1 - (last * k).transpose(-1, -2) @ g1,
        b1 - (last * g1).sum(-2, keepdim=True),
        w2 - (last * hidden).transpose(-1, -2) @ g2,
        b2 - (last * g2).sum(-2, keepdim=True),
    )
    return q + layer_norm(qz2, gamma, beta), candidate


def choose_rows(old: FastState, new: FastState, mask: Tensor) -> FastState:
    """Select without modifying either source; padding remains bitwise unchanged."""
    return FastState(
        *(torch.where(mask.reshape(-1, 1, 1, 1), b, a) for a, b in zip(old, new))
    )


def scan_update(
    state: FastState,
    q: Tensor,
    k: Tensor,
    target: Tensor,
    eta: Tensor,
    gamma: Tensor,
    beta: Tensor,
    valid: Tensor,
) -> tuple[Tensor, FastState]:
    """Scan recurrent anchors without merging their independent inner updates."""
    outputs = []
    for i in range(q.shape[1]):
        readout, candidate = dual_update(
            state, q[:, i], k[:, i], target[:, i], eta[:, i], gamma, beta
        )
        state = choose_rows(state, candidate, valid[:, i])
        outputs.append(readout)
    return torch.stack(outputs, 1), state


def scan_update_elastic(
    state: FastState,
    anchor_init: FastState,
    q: Tensor,
    k: Tensor,
    target: Tensor,
    eta: Tensor,
    gamma: Tensor,
    beta: Tensor,
    valid: Tensor,
    decay: float,
) -> tuple[Tensor, FastState]:
    """Scan recurrent anchors with elastic weight decay toward learned W0."""
    outputs = []
    for i in range(q.shape[1]):
        readout, candidate = dual_update(
            state, q[:, i], k[:, i], target[:, i], eta[:, i], gamma, beta
        )
        decayed = FastState(
            *(c - decay * (s - w0) for c, s, w0 in zip(candidate, state, anchor_init))
        )
        state = choose_rows(state, decayed, valid[:, i])
        outputs.append(readout)
    return torch.stack(outputs, 1), state


def scan_update_with_diagnostics(
    state: FastState,
    q: Tensor,
    k: Tensor,
    target: Tensor,
    eta: Tensor,
    gamma: Tensor,
    beta: Tensor,
    valid: Tensor,
) -> tuple[Tensor, FastState, Tensor]:
    """Keep per-anchor updates and diagnostics while batching spatial operations."""
    outputs, updates = [], []
    for i in range(q.shape[1]):
        previous = state
        readout, candidate = dual_update(
            state, q[:, i], k[:, i], target[:, i], eta[:, i], gamma, beta
        )
        state = choose_rows(state, candidate, valid[:, i])
        updates.append(
            (
                sum(
                    (a.detach() - z.detach()).square().sum()
                    for a, z in zip(state, previous)
                )
                / sum(a.numel() for a in state)
            ).sqrt()
        )
        outputs.append(readout)
    return torch.stack(outputs, 1), state, torch.stack(updates).mean()


def scan_update_elastic_with_diagnostics(
    state: FastState,
    anchor_init: FastState,
    q: Tensor,
    k: Tensor,
    target: Tensor,
    eta: Tensor,
    gamma: Tensor,
    beta: Tensor,
    valid: Tensor,
    decay: float,
) -> tuple[Tensor, FastState, Tensor]:
    """Scan recurrent anchors with elastic decay and per-anchor diagnostics."""
    outputs, updates = [], []
    for i in range(q.shape[1]):
        previous = state
        readout, candidate = dual_update(
            state, q[:, i], k[:, i], target[:, i], eta[:, i], gamma, beta
        )
        decayed = FastState(
            *(c - decay * (s - w0) for c, s, w0 in zip(candidate, state, anchor_init))
        )
        state = choose_rows(state, decayed, valid[:, i])
        updates.append(
            (
                sum(
                    (a.detach() - z.detach()).square().sum()
                    for a, z in zip(state, previous)
                )
                / sum(a.numel() for a in state)
            ).sqrt()
        )
        outputs.append(readout)
    return torch.stack(outputs, 1), state, torch.stack(updates).mean()


# Compilation caches kernels, never sequence state. Eager is the reference path.
compiled_scan_update = torch.compile(scan_update, fullgraph=True, dynamic=False)
compiled_scan_update_elastic = torch.compile(
    scan_update_elastic, fullgraph=True, dynamic=False
)
compiled_scan_with_diagnostics = torch.compile(
    scan_update_with_diagnostics, fullgraph=True, dynamic=False
)
compiled_scan_elastic_with_diagnostics = torch.compile(
    scan_update_elastic_with_diagnostics, fullgraph=True, dynamic=False
)


def token_positions(
    position: Tensor,
    valid: Tensor,
    slots: int,
    mode: str,
    *,
    anchor_stride: int | None = None,
) -> Tensor:
    stride = slots if anchor_stride is None else anchor_stride
    anchor = position[:, None] + valid.long().cumsum(1) - valid.long()
    slot = torch.arange(slots, device=position.device)
    if mode == "flattened":
        return anchor[..., None] * stride + slot
    if mode == "shared_temporal":
        return anchor[..., None].expand(-1, -1, slots)
    if mode == "slot_only":
        return slot.expand(*anchor.shape, -1)
    raise ValueError(mode)


def rotary(
    x: Tensor,
    positions: Tensor,
    theta: float,
    *,
    inv_freq: Tensor | None = None,
) -> Tensor:
    """Official half-split rotation; x [B,T,H,M,D]."""
    d = x.shape[-1]
    inv = (
        theta ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
        if inv_freq is None
        else inv_freq
    )
    angles = positions.to(x.dtype)[..., None] * inv
    angles = torch.cat((angles, angles), -1).unsqueeze(2)
    a, b = x.chunk(2, -1)
    return x * angles.cos() + torch.cat((-b, a), -1) * angles.sin()


def _ttt_body(
    x_active: Tensor,
    state: FastState,
    anchor_init: FastState | None,
    q_positions: Tensor,
    valid: Tensor,
    inv_freq: Tensor,
    prefix_recip: Tensor,
    prefix_idx: Tensor,
    pre_norm_w: Tensor | None,
    pre_norm_b: Tensor | None,
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    lr_w: Tensor,
    lr_b: Tensor,
    token_bias: Tensor,
    gamma: Tensor,
    beta: Tensor,
    post_norm_w: Tensor,
    post_norm_b: Tensor,
    o_w: Tensor,
    gate: Tensor,
    num_heads: int,
    write: int,
    pad_right: int,
    base_lr: float,
    decay: float,
    compile_inner: bool = False,
) -> tuple[Tensor, FastState, Tensor]:
    b, t, active, width = x_active.shape
    head_dim = width // num_heads
    x = x_active.float()
    if pre_norm_w is not None:
        x = F.layer_norm(x, (width,), pre_norm_w, pre_norm_b, 1e-6)
    x_write = x if write == active else x[:, :, :write]
    q = F.linear(x, q_w).reshape(b, t, active, num_heads, head_dim).transpose(2, 3)
    k = F.linear(x_write, k_w).reshape(b, t, write, num_heads, head_dim).transpose(2, 3)
    v = F.linear(x_write, v_w).reshape(b, t, write, num_heads, head_dim).transpose(2, 3)
    lr_logits = F.linear(x_write, lr_w, lr_b)

    q = rotary(q, q_positions, 0.0, inv_freq=inv_freq)
    k = rotary(
        k, q_positions if write == active else q_positions[..., :write], 0.0, inv_freq=inv_freq
    )
    target = v - k
    key_lr = lr_logits.sigmoid().permute(0, 1, 3, 2).unsqueeze(-2) * (
        base_lr / head_dim
    )
    prefix = (prefix_recip + token_bias[prefix_idx]).clamp_min(0)
    eta = prefix.reshape(1, 1, 1, active, 1) * key_lr
    use_compiled = compile_inner and x.is_cuda and not torch.compiler.is_compiling()
    if decay > 0.0:
        scan_fn = (
            compiled_scan_elastic_with_diagnostics
            if use_compiled
            else scan_update_elastic_with_diagnostics
        )
        readout, state, update_rms = scan_fn(
            state, anchor_init, q, k, target, eta, gamma, beta, valid, decay
        )
    else:
        scan_fn = (
            compiled_scan_with_diagnostics
            if use_compiled
            else scan_update_with_diagnostics
        )
        readout, state, update_rms = scan_fn(
            state, q, k, target, eta, gamma, beta, valid
        )
    readout = readout.transpose(2, 3).reshape(b, t, active, width)
    output = (
        F.linear(F.layer_norm(readout, (width,), post_norm_w, post_norm_b, 1e-6), o_w)
        * gate.tanh()
    )
    output = output * valid[..., None, None]
    if pad_right > 0:
        output = F.pad(output, (0, 0, 0, pad_right))
    return output, state, update_rms


class FastWeightTTT(nn.Module):
    """FP32 TTT branch with [B,T,M,D] readouts in the input activation dtype."""

    def __init__(self, config: TTTConfig):
        super().__init__()
        self.config = config
        d, h = config.hidden_size // config.num_heads, config.num_heads
        self.pre_norm = (
            nn.LayerNorm(config.hidden_size, eps=1e-6) if config.use_pre_norm else None
        )
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            layer = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            nn.init.normal_(
                layer.weight, std=config.o_proj_std if name == "o_proj" else 0.02
            )
            setattr(self, name, layer)
        self.lr_proj = nn.Linear(config.hidden_size, h)
        nn.init.normal_(self.lr_proj.weight, std=0.02)
        nn.init.zeros_(self.lr_proj.bias)
        self.token_bias = nn.Parameter(torch.zeros(config.tokens_per_anchor))
        self.w1 = nn.Parameter(torch.randn(h, d, config.mlp_ratio * d) * 0.02)
        self.b1 = nn.Parameter(torch.zeros(h, 1, config.mlp_ratio * d))
        self.w2 = nn.Parameter(torch.randn(h, config.mlp_ratio * d, d) * 0.02)
        self.b2 = nn.Parameter(torch.zeros(h, 1, d))
        self.gamma = nn.Parameter(torch.ones(h, 1, d))
        self.beta = nn.Parameter(torch.zeros(h, 1, d))
        self.post_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        # RoboTTT Eq. (3): alpha is a vector in R^d, one value per channel.
        self.gate = nn.Parameter(torch.full((config.hidden_size,), config.gate_init))
        # Non-persistent caches keep checkpoint state_dict() bit-identical.
        self._fp32_verified = False
        self._inv_freq_cache: dict[torch.device, Tensor] = {}
        self._prefix_cache: dict[tuple[int, int, torch.device], tuple[Tensor, Tensor]] = {}

    def _require_fp32_parameters(self) -> None:
        if self._fp32_verified and self.w1.dtype == torch.float32:
            return
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            self._fp32_verified = False
            raise TypeError(
                "FastWeightTTT requires FP32 parameters; converting quantized "
                "initial weights back to FP32 does not restore their precision"
            )
        self._fp32_verified = True

    def _get_inv_freq(self, device: torch.device) -> Tensor:
        inv = self._inv_freq_cache.get(device)
        if inv is None:
            d = self.config.hidden_size // self.config.num_heads
            inv = self.config.rope_theta ** (
                -torch.arange(0, d, 2, device=device, dtype=torch.float32) / d
            )
            self._inv_freq_cache[device] = inv
        return inv

    def _get_prefix_tensors(
        self, active: int, write: int, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        key = (active, write, device)
        cached = self._prefix_cache.get(key)
        if cached is None:
            prefix_idx = torch.arange(active, device=device).clamp_max(write - 1)
            prefix_recip = (prefix_idx + 1).to(torch.float32).reciprocal()
            cached = (prefix_idx, prefix_recip)
            self._prefix_cache[key] = cached
        return cached

    def initial_state(self, batch: int) -> FastState:
        self._require_fp32_parameters()
        # Called inside module.forward while FSDP parameters are unsharded.
        return FastState(
            *(
                x.unsqueeze(0).expand(batch, -1, -1, -1).clone()
                for x in (self.w1, self.b1, self.w2, self.b2)
            )
        )

    def forward(
        self,
        x: Tensor,
        incoming: FastState | None,
        position: Tensor,
        valid: Tensor,
        reset: Tensor | None = None,
        *,
        active_tokens: int | None = None,
        write_tokens: int | None = None,
    ) -> tuple[Tensor, FastState, Tensor]:
        self._require_fp32_parameters()
        if incoming is not None and any(p.dtype != torch.float32 for p in incoming):
            raise TypeError("Incoming fast memory must retain FP32 precision")
        b, t, m, width = x.shape
        cfg = self.config
        if m != cfg.tokens_per_anchor:
            raise ValueError(
                f"Expected {cfg.tokens_per_anchor} tokens per anchor; got {m}"
            )
        active = m if active_tokens is None else active_tokens
        if type(active) is not int or not 1 <= active <= m:
            raise ValueError(
                "active_tokens must be an integer in [1, tokens_per_anchor]"
            )
        write = active if write_tokens is None else write_tokens
        if type(write) is not int or not 1 <= write <= active:
            raise ValueError(
                "write_tokens must be an integer in [1, active_tokens]"
            )
        input_dtype = x.dtype
        with torch.autocast(x.device.type, enabled=False):
            anchor_init = (
                self.initial_state(b)
                if incoming is None or reset is not None or cfg.fast_weight_decay > 0.0
                else None
            )
            state = anchor_init if incoming is None else incoming
            if reset is not None:
                state = choose_rows(state, anchor_init, reset)

            # Compact stride advances by write_tokens so written memories stay
            # contiguous across anchors while lookahead tokens [write:active]
            # read without advancing or polluting the fast weights.
            anchor_stride = write if cfg.compact_active_positions else m
            q_positions = token_positions(
                position, valid, active, cfg.position_mode, anchor_stride=anchor_stride
            )
            inv_freq = self._get_inv_freq(x.device)
            prefix_idx, prefix_recip = self._get_prefix_tensors(active, write, x.device)
            output, state, update_rms = _ttt_body(
                x[:, :, :active],
                state,
                anchor_init,
                q_positions,
                valid,
                inv_freq,
                prefix_recip,
                prefix_idx,
                None if self.pre_norm is None else self.pre_norm.weight,
                None if self.pre_norm is None else self.pre_norm.bias,
                self.q_proj.weight,
                self.k_proj.weight,
                self.v_proj.weight,
                self.lr_proj.weight,
                self.lr_proj.bias,
                self.token_bias,
                self.gamma,
                self.beta,
                self.post_norm.weight,
                self.post_norm.bias,
                self.o_proj.weight,
                self.gate,
                cfg.num_heads,
                write,
                m - active,
                cfg.base_lr,
                cfg.fast_weight_decay,
                cfg.compile_inner,
            )
        return output.to(input_dtype), state, update_rms
