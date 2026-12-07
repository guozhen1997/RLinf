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
"""FSDP TBPTT sequence SFT worker for RoboTTT (PR #1861 checkpoint compatible)."""

import os

import numpy as np
import torch

from rlinf.data.datasets.gr00t.sequence import (
    build_gr00t_sequence_dataloader,
    slice_sequence_segment,
)
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import memory_state_rms
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.utils import clear_memory
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

VALID_LOSS_NORMALIZATIONS = {"per_anchor", "per_sequence"}


def configure_sequence_determinism(enabled: bool) -> None:
    """Fix CUDA and compiler algorithm selection before model initialization."""
    if type(enabled) is not bool:
        raise TypeError("deterministic_training must be a boolean")
    if not enabled:
        return
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if workspace not in {":4096:8", ":16:8"}:
        raise ValueError(
            "Deterministic training requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def sequence_policy_seeds(
    batch: dict, start: int, end: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Derive deterministic per-anchor policy noise seeds for predicted_final mode."""
    b, length = batch["anchor_valid"].shape
    descriptions = batch["descriptions"]
    if len(descriptions) != b or not 0 <= start < end <= length:
        raise ValueError("Policy seeds require valid sequence descriptions and segment")
    result = torch.zeros((b, end - start), dtype=torch.long)
    for row, description in enumerate(descriptions):
        anchors = description["anchors"]
        for index in range(start, end):
            if not batch["anchor_valid"][row, index]:
                continue
            result[row, index - start] = int(
                np.random.SeedSequence(
                    [
                        seed,
                        description["epoch"],
                        description["episode"],
                        anchors[index],
                        90211,
                    ]
                ).generate_state(1)[0]
            )
    return result.to(device=device)


def synchronized_active_length(
    anchor_valid: torch.Tensor,
    segment_length: int,
    device: torch.device,
    *,
    skip_trailing_empty: bool = True,
) -> int:
    """Return the smallest segment-aligned length covering all valid anchors across ranks."""
    length = anchor_valid.shape[1]
    if not skip_trailing_empty:
        return length
    local_max = int(anchor_valid.sum(dim=1).max().item()) if anchor_valid.numel() else 0
    tensor = torch.tensor(local_max, device=device, dtype=torch.int64)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    global_max = int(tensor.item())
    aligned = (
        (max(1, global_max) + segment_length - 1) // segment_length
    ) * segment_length
    return min(length, aligned)


class FSDPRoboTTTSftWorker(FSDPVlaSftWorker):
    """Train GR00T N1.7 + RoboTTT with full-episode TBPTT and PR #1861 checkpoints."""

    def build_dataloader(self, data_paths, eval_dataset: bool = False):
        return build_gr00t_sequence_dataloader(
            self.cfg, self._world_size, self._rank, data_paths, eval_dataset
        )

    def init_worker(self):
        configure_sequence_determinism(
            bool(self.cfg.actor.get("deterministic_training", False))
        )
        loss_norm = self.cfg.data.robottt.get("loss_normalization", "per_anchor")
        if loss_norm not in VALID_LOSS_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported loss_normalization {loss_norm!r}; "
                f"expected one of {sorted(VALID_LOSS_NORMALIZATIONS)}"
            )
        self._loss_normalization = loss_norm
        self._skip_trailing_empty_segments = bool(
            self.cfg.actor.model.get("skip_trailing_empty_segments", True)
        )
        tf32_precision = self.cfg.actor.model.get("tf32_matmul_precision", "highest")
        if tf32_precision:
            torch.set_float32_matmul_precision(str(tf32_precision))
        super().init_worker()

    def optimizer_step(self) -> tuple[float, list[float]]:
        """Fail fast on non-finite gradients instead of skipping step while advancing LR."""
        self.grad_scaler.unscale_(self.optimizer)
        grad_norm = self._strategy.clip_grad_norm_(model=self.model)
        finite = torch.isfinite(
            torch.as_tensor(grad_norm, device=self.device, dtype=torch.float32)
        ).to(torch.int32)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not bool(finite.item()):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"Non-finite gradient norm ({grad_norm}); optimizer not stepped"
            )
        self.optimizer_steps += 1
        self.grad_scaler.step(optimizer=self.optimizer)
        if self.ema is not None:
            self.ema.update(self.model)
        self.grad_scaler.update()
        lr_list = [group["lr"] for group in self.optimizer.param_groups]
        return grad_norm, lr_list

    def _prepare_batch_denominator(self, batch: dict) -> dict:
        if self._loss_normalization != "per_anchor":
            return batch
        b = batch["anchor_valid"].shape[0]
        local_valid = (
            (batch["anchor_valid"] & batch["supervision"])
            .sum()
            .to(device=self.device, dtype=torch.float32)
        )
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(local_valid, op=torch.distributed.ReduceOp.SUM)
            mean_valid_per_seq = local_valid.item() / (self._world_size * b)
        else:
            mean_valid_per_seq = local_valid.item() / b
        return {
            **batch,
            "denominator": torch.full(
                (b,), max(1.0, float(mean_valid_per_seq)), dtype=torch.float32
            ),
        }

    def _validate_sequence_batch_on_cpu(self, batch: dict, active_length: int) -> None:
        """Validate masks and denominators once on CPU to avoid per-segment GPU syncs."""
        anchor_valid = batch["anchor_valid"][:, :active_length]
        supervision = batch["supervision"][:, :active_length]
        denominator = batch["denominator"]
        if not bool((denominator > 0).all()):
            raise ValueError(
                "Every sequence must have a positive supervision denominator"
            )
        b, total_len = batch["anchor_valid"].shape
        action_mask = batch["action_mask"].reshape(
            b, total_len, *batch["action_mask"].shape[1:]
        )[:, :active_length]
        action_valid = action_mask.bool().any(dim=-1)
        selected = anchor_valid & supervision
        if bool((selected & ~action_valid.any(dim=-1)).any()):
            raise ValueError("Supervised anchors must contain valid actions")
        if bool(self.cfg.actor.model.get("padding_aware_ttt", True)) and bool(
            self.cfg.actor.model.rl_head_config.get("use_ttt", False)
        ):
            horizon = int(self.cfg.actor.model.get("memory_action_horizon", 16))
            if bool(anchor_valid.any()) and bool(
                action_valid[anchor_valid, horizon:].any()
            ):
                raise ValueError(
                    "action_mask supervises steps beyond configured memory_action_horizon"
                )

    def _forward_backward_sequence(
        self, batch: dict, *, is_last_micro_batch: bool, backward_scale: float
    ) -> dict:
        batch = self._prepare_batch_denominator(batch)
        b, length = batch["anchor_valid"].shape
        segment_length = int(self.cfg.actor.model.tbptt_segment_length)
        if segment_length <= 0 or length % segment_length:
            raise ValueError(
                f"max_anchors ({length}) must divide evenly by "
                f"tbptt_segment_length ({segment_length})"
            )
        active_length = synchronized_active_length(
            batch["anchor_valid"],
            segment_length,
            self.device,
            skip_trailing_empty=self._skip_trailing_empty_segments,
        )
        self._validate_sequence_batch_on_cpu(batch, active_length)
        use_ttt = bool(self.cfg.actor.model.rl_head_config.get("use_ttt", False))
        memory = None
        total_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        all_finite = torch.ones((), device=self.device, dtype=torch.bool)
        updates: list[torch.Tensor] = []
        for start in range(0, active_length, segment_length):
            end = start + segment_length
            segment = slice_sequence_segment(batch, start, end, self.device)
            segment["validated_on_cpu"] = True
            if use_ttt:
                segment["policy_noise_seed"] = sequence_policy_seeds(
                    batch, start, end, int(self.cfg.actor.seed), self.device
                )
            sync = is_last_micro_batch and end == active_length
            with self.before_micro_batch(self.model, sync):
                with self.amp_context:
                    kwargs = {"memory": memory} if use_ttt else {}
                    output = self.model(
                        forward_type=ForwardType.SFT, data=segment, **kwargs
                    )
                loss = output["loss"]
                all_finite = all_finite & torch.isfinite(loss.detach())
                mem_finite = output.get("memory_finite")
                if mem_finite is not None:
                    all_finite = all_finite & mem_finite
                self.grad_scaler.scale(loss * backward_scale).backward()
            if use_ttt:
                if output.get("memory") is None:
                    raise RuntimeError("TTT forward must return its candidate memory")
                memory = output["memory"].detach()
                updates.append(output["ttt_update_rms"].detach())
            total_loss = total_loss + loss.detach().float()

        # Single end-of-sequence finiteness barrier before optimizer_step().
        finite_int = all_finite.to(torch.int32)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(finite_int, op=torch.distributed.ReduceOp.MIN)
        if not bool(finite_int.item()):
            raise FloatingPointError(
                "Non-finite RoboTTT sequence loss or fast state; optimizer not stepped"
            )
        mean_update = (
            float(torch.stack(updates).mean().item()) if updates else 0.0
        )
        return {
            "loss": float(total_loss.item()),
            "valid_anchors": float(batch["anchor_valid"].sum().item()) / max(1, b),
            "active_length": float(active_length),
            "ttt_update_rms": mean_update,
            "ttt_state_rms": memory_state_rms(memory) if use_ttt else 0.0,
        }

    def run_training(self) -> dict:
        with self.worker_timer():
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            backward_scale = 1.0 / self.gradient_accumulation
            step_records = []
            for idx in range(self.gradient_accumulation):
                batch = next(self.data_iter)
                self._data_iter_offset += 1
                step_records.append(
                    self._forward_backward_sequence(
                        batch,
                        is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                        backward_scale=backward_scale,
                    )
                )
            grad_norm, _ = self.optimizer_step()
            self.optimizer.zero_grad(set_to_none=True)
            self.lr_scheduler.step()

            if self.global_step > 0 and self.global_step % 1000 == 0:
                clear_memory()

            metrics = {
                "loss": sum(r["loss"] for r in step_records) * backward_scale,
                "valid_anchors": sum(r["valid_anchors"] for r in step_records),
                "active_length": sum(r["active_length"] for r in step_records)
                / len(step_records),
                "ttt_update_rms": sum(r["ttt_update_rms"] for r in step_records)
                / len(step_records),
                "ttt_state_rms": sum(r["ttt_state_rms"] for r in step_records)
                / len(step_records),
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "grad_norm": float(grad_norm)
                if isinstance(grad_norm, torch.Tensor)
                else float(grad_norm),
            }
            return all_reduce_dict(metrics, op=torch.distributed.ReduceOp.AVG)
