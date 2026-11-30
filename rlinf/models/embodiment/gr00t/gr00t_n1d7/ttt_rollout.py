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
"""Environment-owned, transactional rollout memory manager for RoboTTT."""

from collections.abc import Hashable, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from .ttt import FastState, TTTMemory, memory_state_rms
from .ttt_dit import ttt_predict_actions


def _snapshot(memory: TTTMemory) -> TTTMemory:
    return TTTMemory(
        tuple(
            FastState(*(x.detach().clone() for x in layer)) for layer in memory.layers
        ),
        memory.position.detach().clone(),
    )


def _normalize_env_ids(env_ids: Sequence[Hashable] | Tensor) -> tuple[Hashable, ...]:
    if isinstance(env_ids, Tensor):
        if env_ids.ndim != 1:
            raise ValueError("Expected one-dimensional environment IDs")
        env_ids = env_ids.tolist()
    if isinstance(env_ids, (str, bytes)):
        raise TypeError("Expected a sequence of environment IDs, not a string")
    ids = tuple(env_ids)
    if any(not isinstance(value, Hashable) for value in ids):
        raise TypeError("Environment IDs must be hashable")
    if len(set(ids)) != len(ids):
        raise ValueError("Environment IDs must be unique within a batch")
    return ids


def _validate_candidate(
    result: dict[str, Any], size: int, expected: Tensor, previous: TTTMemory | None
) -> TTTMemory:
    actions = result.get("actions")
    if not isinstance(actions, Tensor) or actions.ndim < 2 or actions.shape[0] != size:
        raise ValueError("Predicted actions must have one row per environment")
    if not actions.is_floating_point() or not torch.isfinite(actions).all():
        raise ValueError("Predicted actions must be finite floating-point values")
    memory = result.get("memory")
    if not isinstance(memory, TTTMemory) or not memory.layers:
        raise TypeError("TTTRolloutState requires a nonempty TTTMemory candidate")
    position = memory.position
    if (
        not isinstance(position, Tensor)
        or position.shape != (size,)
        or position.dtype != torch.long
    ):
        raise ValueError("Memory position must be an int64 vector, one per environment")
    if not torch.equal(position, expected.to(position.device)):
        raise ValueError("Memory position must advance exactly once per prediction")
    if previous is not None and len(memory.layers) != len(previous.layers):
        raise ValueError("Memory layer count changed during rollout")
    for index, layer in enumerate(memory.layers):
        if not isinstance(layer, FastState):
            raise TypeError("Each memory layer must be a FastState")
        for part, value in enumerate(layer):
            if (
                not isinstance(value, Tensor)
                or value.ndim != 4
                or value.shape[0] != size
                or value.numel() == 0
            ):
                raise ValueError("Fast memory must contain nonempty 4D tensors")
            if value.dtype != torch.float32:
                raise TypeError("Fast memory must retain FP32 precision")
            if not torch.isfinite(value).all():
                raise ValueError("Fast memory must contain only finite values")
            if value.device != position.device:
                raise ValueError("Fast memory and position must share a device")
            if (
                previous is not None
                and value.shape != previous.layers[index][part].shape
            ):
                raise ValueError("Fast memory tensor shape changed during rollout")
    return memory


class TTTRolloutState:
    """Carry detached FP32 fast-weight memory indexed by stable environment ID.

    Supports ``carry`` (persist within each episode) and ``reset`` (ablation that
    starts every chunk from W0 while retaining intra-chunk prefix adaptation).
    """

    def __init__(self, model: nn.Module, mode: str = "carry") -> None:
        if mode not in {"carry", "reset"}:
            raise ValueError("TTTRolloutState mode must be 'carry' or 'reset'")
        self.model = model
        self._mode = mode
        self._memory: TTTMemory | None = None
        self._env_ids: tuple[Hashable, ...] | None = None
        self._pending_resets: set[Hashable] = set()

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in {"carry", "reset"}:
            raise ValueError("TTTRolloutState mode must be 'carry' or 'reset'")
        self._mode = value

    def reset(self, env_ids: Sequence[Hashable] | Tensor | None = None) -> None:
        """Clear all history or mark selected active environments to reset on next step."""
        if env_ids is None:
            self._memory = None
            self._env_ids = None
            self._pending_resets.clear()
            return
        ids = _normalize_env_ids(env_ids)
        active = set(self._env_ids or ())
        if any(env_id not in active for env_id in ids):
            raise ValueError("Cannot reset an environment outside the active ID set")
        self._pending_resets.update(ids)

    def predict(
        self,
        data: Any,
        env_ids: Sequence[Hashable] | Tensor | None = None,
        reset_mask: Tensor | None = None,
        policy_noise: Tensor | None = None,
    ) -> dict[str, Any]:
        """Predict one action chunk and atomically commit the validated memory state."""
        if env_ids is None:
            batch_size = _infer_batch_size(data)
            ids = tuple(range(batch_size))
        else:
            ids = _normalize_env_ids(env_ids)
        size = len(ids)
        if not size:
            raise ValueError("TTTRolloutState requires at least one environment")

        # If the active environment set changed (e.g. a new eval batch layout),
        # start cleanly instead of mixing unrelated histories.
        if self._env_ids is not None and set(ids) != set(self._env_ids):
            self.reset()

        if reset_mask is not None:
            if not isinstance(reset_mask, Tensor):
                reset_mask = torch.as_tensor(reset_mask, dtype=torch.bool)
            reset_mask = reset_mask.to(dtype=torch.bool).reshape(-1)
            if reset_mask.shape != (size,):
                raise ValueError(
                    f"reset_mask must have length {size}, got {tuple(reset_mask.shape)}"
                )

        incoming = None
        device = torch.device("cpu")
        if self._memory is not None:
            device = self._memory.position.device
            old_rows = {env_id: index for index, env_id in enumerate(self._env_ids)}
            indices = torch.tensor([old_rows[env_id] for env_id in ids], device=device)
            incoming = self._memory.reorder(indices)

        reset = torch.tensor(
            [self._mode == "reset" or env_id in self._pending_resets for env_id in ids],
            dtype=torch.bool,
            device=device,
        )
        if reset_mask is not None:
            reset = reset | reset_mask.to(device)

        position = (
            torch.zeros(size, dtype=torch.long, device=device)
            if incoming is None
            else incoming.position.clone()
        )
        expected = torch.where(reset, 0, position) + 1

        with torch.no_grad():
            result = ttt_predict_actions(
                self.model,
                data,
                memory=incoming,
                policy_noise=policy_noise,
                reset_mask=reset if reset.any() else None,
                memory_mode=self._mode,
            )

        candidate = _validate_candidate(result, size, expected, self._memory)
        owned = _snapshot(candidate)
        self._memory, self._env_ids = owned, ids
        self._pending_resets.clear()
        return {
            **result,
            "actions": result["actions"].detach(),
            "memory": candidate.detach(),
            "ttt_state_rms": memory_state_rms(candidate),
        }


def _infer_batch_size(data: Any) -> int:
    for key in ("state", "embodiment_id", "input_ids"):
        if key in data and isinstance(data[key], Tensor):
            return int(data[key].shape[0])
    for value in data.values():
        if isinstance(value, Tensor) and value.ndim >= 1:
            return int(value.shape[0])
    raise ValueError("Unable to infer batch size from policy inputs")
