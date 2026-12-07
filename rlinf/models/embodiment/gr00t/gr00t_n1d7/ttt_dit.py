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
"""GR00T N1.7 DiT integration for RoboTTT fast-weight memory."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from gr00t.model.modules.dit import AlternateVLDiT, BasicTransformerBlock, _sdpa_context
from omegaconf import OmegaConf
from torch import nn

from .ttt import FastWeightTTT, TTTConfig, TTTMemory, choose_rows

VALID_MEMORY_SOURCES = {"supervised_noisy", "clean_gt", "predicted_final"}


class TTTTransformerBlock(BasicTransformerBlock):
    """GR00T DiT block augmented with an explicit, caller-owned FastWeightTTT layer."""

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        temb=None,
        *,
        incoming=None,
        position=None,
        anchor_valid=None,
        reset_mask=None,
        active_tokens=None,
        write_tokens=None,
    ):
        if anchor_valid is None:
            raise ValueError(
                "TTTTransformerBlock requires an explicit memory protocol via "
                "ttt_sequence_forward or ttt_predict_actions"
            )
        normed = (
            self.norm1(hidden_states, temb)
            if self.norm_type == "ada_norm"
            else self.norm1(hidden_states)
        )
        if self.pos_embed is not None:
            normed = self.pos_embed(normed)
        with _sdpa_context():
            attention = self.attn1(
                normed,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=(
                    encoder_attention_mask
                    if encoder_hidden_states is not None
                    else attention_mask
                ),
            )
        if self.final_dropout:
            attention = self.final_dropout(attention)
        hidden_states = attention + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        b, t = anchor_valid.shape
        residual, candidate, update = self.ttt(
            hidden_states.reshape(b, t, *hidden_states.shape[1:]),
            incoming,
            position,
            anchor_valid,
            reset_mask,
            active_tokens=active_tokens,
            write_tokens=write_tokens,
        )
        hidden_states = hidden_states + residual.flatten(0, 1).to(hidden_states.dtype)
        hidden_states = self.ff(self.norm3(hidden_states)) + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states, candidate, update


class TTTDiT(AlternateVLDiT):
    """Alternating VL DiT with explicit per-layer fast-weight state propagation."""

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep=None,
        encoder_attention_mask=None,
        return_all_hidden_states=False,
        image_mask=None,
        backbone_attention_mask=None,
        *,
        memory=None,
        anchor_valid=None,
        reset_mask=None,
        active_tokens=None,
        write_tokens=None,
    ):
        if anchor_valid is None:
            raise ValueError(
                "TTTDiT requires an explicit memory protocol via "
                "ttt_sequence_forward or ttt_predict_actions"
            )
        if not self._ttt_enabled:
            result = super().forward(
                hidden_states,
                encoder_hidden_states,
                timestep,
                encoder_attention_mask,
                return_all_hidden_states,
                image_mask,
                backbone_attention_mask,
            )
            return result, None, hidden_states.new_zeros((), dtype=torch.float32)
        if return_all_hidden_states:
            raise ValueError("TTTDiT returns explicit TTTMemory, not hidden snapshots")
        if image_mask is None or backbone_attention_mask is None:
            raise ValueError("Alternating VL DiT requires image and backbone masks")
        b = anchor_valid.shape[0]
        _validate_memory(
            memory, b, len(self.transformer_blocks), check_values=not self.training
        )
        position = (
            torch.zeros(b, device=hidden_states.device, dtype=torch.long)
            if memory is None
            else memory.position
        )
        if reset_mask is not None:
            position = torch.where(reset_mask, 0, position)
        temb = self.timestep_encoder(timestep)
        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        image_attention_mask = image_mask & backbone_attention_mask
        non_image_attention_mask = (~image_mask) & backbone_attention_mask
        states, updates = [], []
        token_mask = None
        seq_len = hidden_states.shape[1]
        eff_active = seq_len if active_tokens is None else active_tokens
        eff_write = eff_active if write_tokens is None else write_tokens
        mask_cache = getattr(self, "_token_mask_cache", None)
        if mask_cache is None:
            mask_cache = {}
            self._token_mask_cache = mask_cache
        if eff_write < eff_active:
            # Block-causal self-attention mask: writable prefix tokens [0:write]
            # (registers + state + executed action chunk) cannot attend to future
            # lookahead action tokens [write:active], preventing cross-anchor
            # future action label leakage through self-attention layers.
            cache_key = (seq_len, eff_active, eff_write, hidden_states.device)
            base_mask = mask_cache.get(cache_key)
            if base_mask is None:
                q_idx = torch.arange(seq_len, device=hidden_states.device)[:, None]
                k_idx = torch.arange(seq_len, device=hidden_states.device)[None, :]
                base_mask = torch.where(
                    q_idx < eff_write,
                    k_idx < eff_write,
                    k_idx < eff_active,
                ).unsqueeze(0)
                mask_cache[cache_key] = base_mask
            token_mask = base_mask.expand(hidden_states.shape[0], -1, -1)
        elif active_tokens is not None:
            cache_key = (seq_len, active_tokens, active_tokens, hidden_states.device)
            base_mask = mask_cache.get(cache_key)
            if base_mask is None:
                base_mask = (
                    torch.arange(seq_len, device=hidden_states.device) < active_tokens
                ).unsqueeze(0)
                mask_cache[cache_key] = base_mask
            token_mask = base_mask.expand(hidden_states.shape[0], -1)
        for index, block in enumerate(self.transformer_blocks):
            cross = index % 2 == 0
            selected_mask = (
                non_image_attention_mask
                if index % (2 * self.attend_text_every_n_blocks) == 0
                else image_attention_mask
            )
            hidden_states, candidate, update = block(
                hidden_states,
                attention_mask=token_mask if not cross else None,
                encoder_hidden_states=encoder_hidden_states if cross else None,
                encoder_attention_mask=selected_mask if cross else None,
                temb=temb,
                incoming=None if memory is None else memory.layers[index],
                position=position,
                anchor_valid=anchor_valid,
                reset_mask=reset_mask,
                active_tokens=active_tokens,
                write_tokens=write_tokens,
            )
            states.append(candidate)
            updates.append(update)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden_states = (
            self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        )
        candidate = TTTMemory(tuple(states), position + anchor_valid.long().sum(1))
        return self.proj_out_2(hidden_states), candidate, torch.stack(updates).mean()


def install_ttt(model, cfg) -> None:
    """Attach FastWeightTTT blocks and register tokens onto a loaded GR00T model."""
    with torch.random.fork_rng(devices=[]):
        _install_ttt(model, cfg)


def _install_ttt(model, cfg) -> None:
    if getattr(model, "_ttt_installed", False):
        raise ValueError("TTT is already installed on this model")
    config = (
        OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    )
    rl_head = config.get("rl_head_config", {})
    enabled = bool(rl_head.get("use_ttt", False))
    options = dict(rl_head.get("ttt", {}))
    registers = int(options.pop("num_register_tokens", 0))
    if registers < 0:
        raise ValueError("num_register_tokens must be nonnegative")
    model._ttt_enabled = enabled
    model._ttt_installed = enabled or registers > 0
    if not model._ttt_installed:
        return
    head = model.action_head
    mask_dims = bool(config.get("mask_padded_action_dims", True))
    valid_dim = int(config.get("valid_action_dim", config.get("action_dim", 12)))
    if mask_dims and not 1 <= valid_dim <= head.action_dim:
        raise ValueError("valid_action_dim must be an integer in [1, action_dim]")
    head._mask_padded_action_dims = mask_dims
    head._valid_action_dim = valid_dim
    dit = head.model
    if not isinstance(dit, AlternateVLDiT) or not dit.config.interleave_self_attention:
        raise ValueError("RoboTTT requires GR00T's alternating VL DiT")
    memory_source = config.get("training_memory_source", "supervised_noisy")
    if memory_source not in VALID_MEMORY_SOURCES:
        raise ValueError(
            f"Unsupported training_memory_source: {memory_source!r}; "
            f"expected one of {sorted(VALID_MEMORY_SOURCES)}"
        )
    model._training_memory_source = memory_source
    clean_write_prob = float(config.get("clean_write_probability", 0.0))
    if not 0.0 <= clean_write_prob <= 1.0:
        raise ValueError("clean_write_probability must be in [0, 1]")
    model._clean_write_probability = clean_write_prob
    padding_aware = bool(config.get("padding_aware_ttt", True))
    horizon = int(config.get("memory_action_horizon", head.action_horizon))
    write_horizon = int(config.get("memory_write_action_horizon", horizon))
    if padding_aware and (not enabled or not 1 <= horizon <= head.action_horizon):
        raise ValueError(
            "padding_aware_ttt requires use_ttt=True and a valid memory_action_horizon"
        )
    if not 1 <= write_horizon <= horizon:
        raise ValueError(
            "memory_write_action_horizon must be in [1, memory_action_horizon]"
        )
    model._padding_aware_ttt = padding_aware
    model._memory_action_horizon = horizon
    model._memory_write_action_horizon = write_horizon
    model._batch_sequence_forward = bool(config.get("batch_sequence_forward", False))
    width = dit.inner_dim
    if enabled:
        options.setdefault("hidden_size", width)
        options.setdefault("tokens_per_anchor", 1 + head.action_horizon + registers)
        ttt_config = TTTConfig(**options)
        if ttt_config.hidden_size != width or ttt_config.tokens_per_anchor != (
            1 + head.action_horizon + registers
        ):
            raise ValueError(
                "TTT dimensions must match state + action + register token count"
            )
    dit.__class__ = TTTDiT
    dit._ttt_enabled = enabled
    if enabled:
        for block in dit.transformer_blocks:
            if type(block) is not BasicTransformerBlock:
                raise ValueError("Install TTT before activation/FSDP wrapping")
            block.__class__ = TTTTransformerBlock
            block.ttt = FastWeightTTT(ttt_config)
            block.ttt._fsdp_wrap_name = "robottt_fast_weights"
    if registers:
        head.ttt_registers = nn.Parameter(torch.randn(1, registers, width) * 0.02)
    head._ttt_register_count = registers
    head.num_inference_timesteps = int(
        config.get("denoising_steps", head.num_inference_timesteps)
    )
    if head.num_inference_timesteps < 1:
        raise ValueError("denoising_steps must be positive")
    memory_mode = config.get("ttt_memory_mode", "carry")
    from .ttt_rollout import TTTRolloutState

    model._ttt_rollout = TTTRolloutState(model, mode=memory_mode) if enabled else None


def cast_model_preserving_ttt_fp32(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast non-TTT parameters to ``dtype`` while keeping TTT weights and buffers FP32.

    Args:
        model: Model before optimizer or distributed wrapping.
        dtype: Compute dtype for floating parameters outside FastWeightTTT.
    """
    fast_parameters = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, FastWeightTTT)
        for parameter in module.parameters()
    }
    for parameter in model.parameters():
        if id(parameter) in fast_parameters:
            if parameter.dtype != torch.float32:
                raise TypeError(
                    "FastWeightTTT initial weights must stay FP32 before precision setup"
                )
        elif parameter.is_floating_point():
            parameter.data = parameter.data.to(dtype)


def sequence_loss(
    action_loss: torch.Tensor,
    action_mask: torch.Tensor,
    anchor_valid: torch.Tensor,
    supervision: torch.Tensor,
    denominator: torch.Tensor,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Reduce masked action errors using the full-sequence or global-anchor denominator."""
    if action_loss.shape != action_mask.shape or action_loss.ndim != 3:
        raise ValueError("Action loss and mask must have matching [B*T,H,A] shapes")
    if anchor_valid.shape != supervision.shape or anchor_valid.ndim != 2:
        raise ValueError("Anchor masks must have matching [B,T] shapes")
    b, t = anchor_valid.shape
    if action_loss.shape[0] != b * t or denominator.shape != (b,):
        raise ValueError("Action batch and denominators must match anchor masks")
    selected = anchor_valid & supervision
    counts = action_mask.float().sum(dim=(1, 2)).reshape(b, t)
    if validate:
        if not torch.all(denominator > 0):
            raise ValueError(
                "Every sequence must have a positive supervision denominator"
            )
        if torch.any(selected & (counts <= 0)):
            raise ValueError("Supervised anchors must contain valid actions")
    per_anchor = action_loss.float().sum(dim=(1, 2)).reshape(b, t) / counts.clamp_min(1)
    masked = torch.where(selected, per_anchor, torch.zeros_like(per_anchor))
    return (masked.sum(1) / denominator.float()).mean()


def _validate_memory(memory, batch_size, layers=None, *, check_values: bool = True):
    if memory is None:
        return
    if memory.position.shape != (batch_size,) or memory.position.dtype != torch.long:
        raise ValueError("Memory position must match the environment batch")
    if check_values and (memory.position < 0).any():
        raise ValueError("Memory positions must be nonnegative")
    if layers is not None and len(memory.layers) != layers:
        raise ValueError("Memory layer count must match the DiT")
    if any(value.dtype != torch.float32 for state in memory.layers for value in state):
        raise TypeError(
            "Fast memory must enter the model in FP32; disable FSDP input casting"
        )
    if any(value.shape[0] != batch_size for state in memory.layers for value in state):
        raise ValueError("Every fast-state tensor must match the environment batch")


def _memory_is_finite(memory) -> torch.Tensor | None:
    """Vectorized GPU-only finiteness check across all fast-weight tensors (0 syncs)."""
    if memory is None or not memory.layers:
        return None
    tensors = [value for state in memory.layers for value in state]
    norms = torch._foreach_norm(tensors)
    return torch.isfinite(torch.stack(norms)).all()


def _finite_memory(memory):
    is_finite = _memory_is_finite(memory)
    if is_finite is not None and not bool(is_finite.item()):
        raise FloatingPointError("Non-finite recurrent fast state")


def _choose_memory(
    base: TTTMemory, replacement: TTTMemory, mask: torch.Tensor
) -> TTTMemory:
    return TTTMemory(
        tuple(choose_rows(a, b, mask) for a, b in zip(base.layers, replacement.layers)),
        torch.where(mask, replacement.position, base.position),
    )


def _encode(model, data, *, training):
    backbone_inputs, action_inputs = model.prepare_input(data)
    head = model.action_head
    head.set_frozen_modules_to_eval_mode()
    if training and getattr(model, "_backbone_frozen", False):
        with torch.no_grad():
            backbone_output = model.backbone(backbone_inputs)
    else:
        backbone_output = model.backbone(backbone_inputs)
    output = head.process_backbone_output(backbone_output)
    state = action_inputs.state
    if state.shape[1] != head.config.state_history_length:
        raise ValueError("State history does not match the action head")
    state_features = head.state_encoder(
        state.view(state.shape[0], 1, -1), action_inputs.embodiment_id
    )
    if training and head.training and head.state_dropout_prob > 0:
        dropped = (
            torch.rand(state_features.shape[0], device=state_features.device)
            < head.state_dropout_prob
        )
        dropped = dropped[:, None, None].to(state_features.dtype)
        state_features = state_features * (1 - dropped)
    features = {
        key: output[key]
        for key in ("backbone_features", "backbone_attention_mask", "image_mask")
    }
    return features, state_features, action_inputs


def _encode_actions(head, actions, buckets, embodiment):
    if head._mask_padded_action_dims:
        dim = actions.shape[-1]
        cache = getattr(head, "_valid_dims_cache", None)
        if cache is None:
            cache = {}
            head._valid_dims_cache = cache
        key = (dim, actions.device)
        valid_dims = cache.get(key)
        if valid_dims is None:
            valid_dims = torch.arange(dim, device=actions.device) < head._valid_action_dim
            cache[key] = valid_dims
        actions = actions.masked_fill(~valid_dims, 0)
    encoded = head.action_encoder(actions, buckets, embodiment)
    if head.config.add_pos_embed:
        seq_len = encoded.shape[1]
        slot_cache = getattr(head, "_pos_slots_cache", None)
        if slot_cache is None:
            slot_cache = {}
            head._pos_slots_cache = slot_cache
        slot_key = (seq_len, encoded.device)
        slots = slot_cache.get(slot_key)
        if slots is None:
            slots = torch.arange(seq_len, dtype=torch.long, device=encoded.device)
            slot_cache[slot_key] = slots
        encoded = encoded + head.position_embedding(slots).unsqueeze(0)
    return encoded


def _velocity(
    head,
    actions,
    buckets,
    embodiment,
    features,
    state,
    memory,
    valid,
    reset=None,
    *,
    active_tokens=None,
    write_tokens=None,
):
    encoded = _encode_actions(head, actions, buckets, embodiment)
    tokens = [state, encoded]
    if head._ttt_register_count:
        tokens.insert(0, head.ttt_registers.expand(actions.shape[0], -1, -1))
    output, candidate, update = head.model(
        hidden_states=torch.cat(tokens, dim=1),
        encoder_hidden_states=features["backbone_features"],
        timestep=buckets,
        image_mask=features["image_mask"],
        backbone_attention_mask=features["backbone_attention_mask"],
        memory=memory,
        anchor_valid=valid,
        reset_mask=reset,
        active_tokens=active_tokens,
        write_tokens=write_tokens,
    )
    prediction = head.action_decoder(output, embodiment)[:, -head.action_horizon :]
    return prediction, candidate, update


def _sample_actions(
    head,
    noise,
    embodiment,
    features,
    state,
    memory,
    valid,
    reset=None,
    *,
    active_tokens=None,
    write_tokens=None,
):
    actions = noise
    dt = 1.0 / head.num_inference_timesteps
    for index in range(head.num_inference_timesteps):
        bucket = int(
            index / float(head.num_inference_timesteps) * head.num_timestep_buckets
        )
        buckets = torch.full((actions.shape[0],), bucket, device=actions.device)
        velocity, _, _ = _velocity(
            head,
            actions,
            buckets,
            embodiment,
            features,
            state,
            memory,
            valid,
            reset,
            active_tokens=active_tokens,
            write_tokens=write_tokens,
        )
        actions = actions + dt * velocity
    return actions


def _write(
    head,
    actions,
    embodiment,
    features,
    state,
    memory,
    valid,
    reset=None,
    *,
    active_tokens=None,
    write_tokens=None,
    return_prediction: bool = False,
):
    buckets = torch.full(
        (actions.shape[0],),
        head.num_timestep_buckets - 1,
        device=actions.device,
        dtype=torch.long,
    )
    prediction, candidate, update = _velocity(
        head,
        actions,
        buckets,
        embodiment,
        features,
        state,
        memory,
        valid,
        reset,
        active_tokens=active_tokens,
        write_tokens=write_tokens,
    )
    if return_prediction:
        return candidate, update, prediction
    return candidate, update


def _resolve_active_tokens(model, head, action_mask, valid, supervision) -> int | None:
    """Validate padded action horizon and return active TTT prefix width.

    Accepts both full-horizon anchors and terminal-masked anchors whose
    supervised steps form a nonempty prefix within ``memory_action_horizon``.
    """
    if not model._padding_aware_ttt:
        return None
    horizon = model._memory_action_horizon
    action_valid = action_mask.bool().any(dim=-1)
    valid_flat = valid.flatten()
    if valid_flat.any() and action_valid[valid_flat, horizon:].any():
        raise ValueError(
            "action_mask supervises steps beyond configured memory_action_horizon"
        )
    supervised_flat = (valid & supervision).flatten()
    if (
        supervised_flat.any()
        and not action_valid[supervised_flat, :horizon].any(dim=-1).all()
    ):
        raise ValueError(
            "Each supervised anchor must have at least one valid action step"
        )
    return head._ttt_register_count + 1 + horizon


def ttt_sequence_forward(model, data: dict, memory: TTTMemory | None = None) -> dict:
    """Run one TBPTT segment forward pass for RoboTTT or sequence baseline."""
    valid = data["anchor_valid"]
    b, t = valid.shape
    if not getattr(model, "_ttt_installed", False):
        if memory is not None:
            raise ValueError("Sequence baseline without TTT does not accept memory")
        backbone_inputs, action_inputs = model.prepare_input(data)
        if getattr(model, "_backbone_frozen", False):
            with torch.no_grad():
                backbone_output = model.backbone(backbone_inputs)
        else:
            backbone_output = model.backbone(backbone_inputs)
        from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead

        output = Gr00tN1d7ActionHead.forward(
            model.action_head, backbone_output, action_inputs
        )
        loss = sequence_loss(
            output["action_loss"],
            output["action_mask"],
            valid,
            data["supervision"],
            data["denominator"],
        )
        return {
            "loss": loss,
            "memory": None,
            "ttt_update_rms": loss.new_zeros(()),
        }

    validated_on_cpu = bool(data.get("validated_on_cpu", False))
    if "validated_on_cpu" in data:
        data = {k: v for k, v in data.items() if k != "validated_on_cpu"}
    _validate_memory(memory, b, check_values=not validated_on_cpu)
    if not validated_on_cpu:
        _finite_memory(memory)
    enabled = model._ttt_enabled
    memory_source = model._training_memory_source
    clean_write_prob = model._clean_write_probability
    seeds = data.get("policy_noise_seed")
    if (
        enabled
        and memory_source == "predicted_final"
        and (seeds is None or seeds.shape != (b, t))
    ):
        raise ValueError("Expected policy_noise_seed with shape [B,T]")
    head = model.action_head
    phase = getattr(head, "_training_profile_range", nullcontext)
    with phase("observation_encoding"):
        features, state, action_inputs = _encode(model, data, training=True)
    actions = action_inputs.action
    if validated_on_cpu:
        active_tokens = (
            head._ttt_register_count + 1 + model._memory_action_horizon
            if model._padding_aware_ttt
            else None
        )
    else:
        active_tokens = _resolve_active_tokens(
            model, head, action_inputs.action_mask, valid, data["supervision"]
        )
    write_horizon = getattr(
        model, "_memory_write_action_horizon", model._memory_action_horizon
    )
    write_tokens = (
        head._ttt_register_count + 1 + write_horizon
        if active_tokens is not None or write_horizon < head.action_horizon
        else None
    )
    noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
    time = head.sample_time(
        actions.shape[0], device=actions.device, dtype=actions.dtype
    )
    time = time[:, None, None]
    trajectory = (1 - time) * noise + time * actions
    target = actions - noise
    buckets = (time[:, 0, 0] * head.num_timestep_buckets).long()
    if not enabled:
        prediction, _, update = _velocity(
            head,
            trajectory,
            buckets,
            action_inputs.embodiment_id,
            features,
            state,
            None,
            valid,
        )
        errors = (
            F.mse_loss(prediction, target, reduction="none") * action_inputs.action_mask
        )
        loss = sequence_loss(
            errors,
            action_inputs.action_mask,
            valid,
            data["supervision"],
            data["denominator"],
            validate=not validated_on_cpu,
        )
        return {"loss": loss, "memory": None, "ttt_update_rms": update}

    def anchor(value, index):
        return value.reshape(b, t, *value.shape[1:])[:, index]

    reset = data.get("reset_mask")
    if (
        memory_source == "supervised_noisy"
        and clean_write_prob == 0.0
        and getattr(model, "_batch_sequence_forward", False)
    ):
        # TTT scans time within each layer; spatial DiT ops use the full B*T batch.
        with phase("supervised_forward"):
            predictions, candidate, update = _velocity(
                head,
                trajectory,
                buckets,
                action_inputs.embodiment_id,
                features,
                state,
                memory,
                valid,
                reset,
                active_tokens=active_tokens,
                write_tokens=write_tokens,
            )
        errors = (
            F.mse_loss(predictions, target, reduction="none")
            * action_inputs.action_mask
        )
        loss = sequence_loss(
            errors,
            action_inputs.action_mask,
            valid,
            data["supervision"],
            data["denominator"],
            validate=not validated_on_cpu,
        )
        memory_finite = _memory_is_finite(candidate)
        if (
            not validated_on_cpu
            and memory_finite is not None
            and not bool(memory_finite.item())
        ):
            raise FloatingPointError("Non-finite recurrent fast state")
        result = {
            "loss": loss,
            "memory": candidate,
            "ttt_update_rms": update,
        }
        if memory_finite is not None:
            result["memory_finite"] = memory_finite
        return result

    clean_schedule = [False] * t
    if memory_source == "supervised_noisy" and clean_write_prob > 0.0:
        # Stratified count keeps exact marginal probability clean_write_prob per
        # anchor while bounding per-segment clean writes to ceil(t * p) to prevent
        # random activation memory spikes on long runs.
        expected = t * clean_write_prob
        base_k = int(expected)
        extra_p = expected - base_k
        flags = torch.zeros(t, device=actions.device, dtype=torch.int32)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            k = base_k + int(torch.rand(1, device=actions.device).item() < extra_p)
            if k > 0:
                chosen = torch.randperm(t, device=actions.device)[:k]
                flags[chosen] = 1
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(flags, src=0)
        clean_schedule = [bool(x) for x in flags.tolist()]

    # Batch action_encoder and positional embeddings across the entire segment
    # once instead of launching small per-anchor kernels inside the loop.
    encoded_traj = _encode_actions(head, trajectory, buckets, action_inputs.embodiment_id)
    clean_bucket_val = head.num_timestep_buckets - 1
    clean_buckets_full = None
    encoded_clean = None
    if memory_source == "clean_gt" or (
        memory_source == "supervised_noisy" and any(clean_schedule)
    ):
        clean_buckets_full = torch.full(
            (actions.shape[0],),
            clean_bucket_val,
            device=actions.device,
            dtype=torch.long,
        )
        encoded_clean = _encode_actions(
            head, actions, clean_buckets_full, action_inputs.embodiment_id
        )
    registers = (
        head.ttt_registers.expand(b, -1, -1) if head._ttt_register_count else None
    )

    dit_outputs, updates = [], []
    dummy_zero = None
    for index in range(t):
        current_features = {
            key: anchor(value, index) for key, value in features.items()
        }
        current_state = anchor(state, index)
        embodiment = anchor(action_inputs.embodiment_id, index)
        current_valid = valid[:, index : index + 1]
        current_reset = reset if index == 0 else None
        tokens = (
            [registers, current_state, anchor(encoded_traj, index)]
            if registers is not None
            else [current_state, anchor(encoded_traj, index)]
        )
        with phase("supervised_forward"):
            dit_out, candidate, update = head.model(
                hidden_states=torch.cat(tokens, dim=1),
                encoder_hidden_states=current_features["backbone_features"],
                timestep=anchor(buckets, index),
                image_mask=current_features["image_mask"],
                backbone_attention_mask=current_features["backbone_attention_mask"],
                memory=memory,
                anchor_valid=current_valid,
                reset_mask=current_reset,
                active_tokens=active_tokens,
                write_tokens=write_tokens,
            )
        dit_outputs.append(dit_out)
        if memory_source == "supervised_noisy":
            if clean_schedule[index]:
                clean_tokens = (
                    [registers, current_state, anchor(encoded_clean, index)]
                    if registers is not None
                    else [current_state, anchor(encoded_clean, index)]
                )
                with phase("memory_write"):
                    clean_out, clean_candidate, clean_update = head.model(
                        hidden_states=torch.cat(clean_tokens, dim=1),
                        encoder_hidden_states=current_features["backbone_features"],
                        timestep=anchor(clean_buckets_full, index),
                        image_mask=current_features["image_mask"],
                        backbone_attention_mask=current_features[
                            "backbone_attention_mask"
                        ],
                        memory=memory,
                        anchor_valid=current_valid,
                        reset_mask=current_reset,
                        active_tokens=active_tokens,
                        write_tokens=write_tokens,
                    )
                # Keep _write attached to autograd with zero numerical effect so
                # FSDP forward/backward hooks stay aligned across all ranks.
                term = 0.0 * clean_out.sum()
                dummy_zero = term if dummy_zero is None else dummy_zero + term
                memory, update = clean_candidate, clean_update
            else:
                memory = candidate
        elif memory_source == "clean_gt":
            clean_tokens = (
                [registers, current_state, anchor(encoded_clean, index)]
                if registers is not None
                else [current_state, anchor(encoded_clean, index)]
            )
            with phase("memory_write"):
                clean_out, memory, update = head.model(
                    hidden_states=torch.cat(clean_tokens, dim=1),
                    encoder_hidden_states=current_features["backbone_features"],
                    timestep=anchor(clean_buckets_full, index),
                    image_mask=current_features["image_mask"],
                    backbone_attention_mask=current_features["backbone_attention_mask"],
                    memory=memory,
                    anchor_valid=current_valid,
                    reset_mask=current_reset,
                    active_tokens=active_tokens,
                    write_tokens=write_tokens,
                )
            term = 0.0 * clean_out.sum()
            dummy_zero = term if dummy_zero is None else dummy_zero + term
        else:
            policy_noise = torch.stack(
                [
                    torch.randn(
                        actions.shape[1:],
                        device=actions.device,
                        dtype=features["backbone_features"].dtype,
                        generator=torch.Generator(device=actions.device).manual_seed(
                            int(seed)
                        ),
                    )
                    for seed in seeds[:, index]
                ]
            )
            with phase("action_sampling"), torch.no_grad():
                predicted = _sample_actions(
                    head,
                    policy_noise,
                    embodiment,
                    current_features,
                    current_state,
                    memory,
                    current_valid,
                    current_reset,
                    active_tokens=active_tokens,
                    write_tokens=write_tokens,
                )
            with phase("memory_write"):
                memory, update, clean_pred = _write(
                    head,
                    predicted.detach(),
                    embodiment,
                    current_features,
                    current_state,
                    memory,
                    current_valid,
                    current_reset,
                    active_tokens=active_tokens,
                    write_tokens=write_tokens,
                    return_prediction=True,
                )
            term = 0.0 * clean_pred.sum()
            dummy_zero = term if dummy_zero is None else dummy_zero + term
        updates.append(update)

    # Batch action_decoder and sequence_loss across all anchors in the segment.
    stacked_out = torch.stack(dit_outputs, dim=1).flatten(0, 1)
    predictions = head.action_decoder(stacked_out, action_inputs.embodiment_id)[
        :, -head.action_horizon :
    ]
    errors = (
        F.mse_loss(predictions, target, reduction="none") * action_inputs.action_mask
    )
    loss = sequence_loss(
        errors,
        action_inputs.action_mask,
        valid,
        data["supervision"],
        data["denominator"],
        validate=not validated_on_cpu,
    )
    if dummy_zero is not None:
        loss = loss + dummy_zero
    memory_finite = _memory_is_finite(memory)
    if not validated_on_cpu and memory_finite is not None and not bool(memory_finite.item()):
        raise FloatingPointError("Non-finite recurrent fast state")
    result = {
        "loss": loss,
        "memory": memory,
        "ttt_update_rms": torch.stack(updates).mean(),
    }
    if memory_finite is not None:
        result["memory_finite"] = memory_finite
    return result


@torch.no_grad()
def ttt_predict_actions(
    model,
    data: dict,
    memory: TTTMemory | None = None,
    *,
    policy_noise: torch.Tensor | None = None,
    reset_mask: torch.Tensor | None = None,
    memory_mode: str = "carry",
) -> dict:
    """Denoise one action chunk and return a single detached candidate TTTMemory."""
    if memory_mode not in {"carry", "reset"}:
        raise ValueError("memory_mode must be 'carry' or 'reset'")
    if not getattr(model, "_ttt_installed", False):
        raise ValueError("ttt_predict_actions requires TTT or register tokens")
    features, state, action_inputs = _encode(model, data, training=False)
    head = model.action_head
    b = state.shape[0]
    device = state.device
    _validate_memory(memory, b)
    _finite_memory(memory)
    if memory_mode == "reset":
        reset_mask = torch.ones(b, device=device, dtype=torch.bool)
    elif reset_mask is not None:
        reset_mask = reset_mask.to(device=device, dtype=torch.bool)
        if reset_mask.shape != (b,):
            raise ValueError("reset_mask must have one entry per environment")
    if policy_noise is None:
        policy_noise = torch.randn(
            (b, head.action_horizon, head.action_dim),
            device=device,
            dtype=features["backbone_features"].dtype,
        )
    if policy_noise.shape != (b, head.action_horizon, head.action_dim):
        raise ValueError(
            "policy_noise must match the full action horizon and action_dim"
        )
    if (
        policy_noise.device != device
        or policy_noise.dtype != features["backbone_features"].dtype
    ):
        policy_noise = policy_noise.to(
            device=device, dtype=features["backbone_features"].dtype
        )
    if not torch.isfinite(policy_noise).all():
        raise FloatingPointError("Non-finite policy noise")
    valid = torch.ones(b, 1, device=device, dtype=torch.bool)
    active_tokens = (
        head._ttt_register_count + 1 + model._memory_action_horizon
        if model._padding_aware_ttt
        else None
    )
    write_horizon = getattr(
        model, "_memory_write_action_horizon", model._memory_action_horizon
    )
    write_tokens = (
        head._ttt_register_count + 1 + write_horizon
        if active_tokens is not None or write_horizon < head.action_horizon
        else None
    )
    actions = _sample_actions(
        head,
        policy_noise,
        action_inputs.embodiment_id,
        features,
        state,
        memory,
        valid,
        reset_mask,
        active_tokens=active_tokens,
        write_tokens=write_tokens,
    )
    if model._ttt_enabled:
        candidate, update = _write(
            head,
            actions,
            action_inputs.embodiment_id,
            features,
            state,
            memory,
            valid,
            reset_mask,
            active_tokens=active_tokens,
            write_tokens=write_tokens,
        )
    else:
        candidate, update = None, actions.new_zeros((), dtype=torch.float32)
    if not torch.isfinite(actions).all():
        raise FloatingPointError("Non-finite predicted model-space actions")
    _finite_memory(candidate)
    return {
        "actions": actions,
        "memory": None if candidate is None else candidate.detach(),
        "ttt_update_rms": update,
    }
