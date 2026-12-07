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
"""Portable action outlier-clipping policy with independent state normalization."""

from __future__ import annotations

import json
from copy import copy
from pathlib import Path

import numpy as np
from gr00t.configs.data.embodiment_configs import ActionRepresentation
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.utils import unnormalize_values_meanstd

ACTION_CLIP_KEY = "action_clip_outliers"


class ActionClippingProcessor(StateActionProcessor):
    """Keep the saved state clipping policy while controlling action clipping separately."""

    def __init__(self, *, action_clip_outliers: bool, **kwargs):
        if type(action_clip_outliers) is not bool:
            raise TypeError("action_clip_outliers must be a boolean")
        self.action_clip_outliers = action_clip_outliers
        super().__init__(**kwargs)

    def apply_action(
        self, action: dict, embodiment_tag: str, state: dict | None = None
    ) -> dict:
        # Shallow copy avoids mutating state normalization or concurrent callers.
        action_view = copy(self)
        action_view.clip_outliers = self.action_clip_outliers
        return StateActionProcessor.apply_action(
            action_view, action, embodiment_tag, state=state
        )

    def unapply_action(
        self, action: dict, embodiment_tag: str, state: dict | None = None
    ) -> dict:
        if self.action_clip_outliers:
            return super().unapply_action(action, embodiment_tag, state=state)

        config = self.modality_configs[embodiment_tag]["action"]
        outputs = {}
        mean_std_keys = config.mean_std_embedding_keys or ()
        for key in config.modality_keys:
            if key not in action:
                raise KeyError(f"Missing action group {key!r} for {embodiment_tag!r}")
            params = self.norm_params[embodiment_tag]["action"][key]
            if key in mean_std_keys:
                outputs[key] = unnormalize_values_meanstd(action[key], params)
            else:
                outputs[key] = (action[key] + 1.0) / 2.0 * (
                    params["max"] - params["min"]
                ) + params["min"]

        if config.action_configs is not None:
            for key, action_config in zip(
                config.modality_keys, config.action_configs, strict=True
            ):
                if (
                    action_config.rep != ActionRepresentation.RELATIVE
                    or not self.use_relative_action
                ):
                    continue
                state_key = action_config.state_key or key
                if state is None or state_key not in state:
                    raise ValueError(
                        f"Expected reference state {state_key!r} for relative action {key!r}"
                    )
                values = outputs[key]
                batched = values.ndim == 3
                if values.ndim not in (2, 3):
                    raise ValueError(
                        "Expected relative actions with shape [T,D] or [B,T,D]"
                    )
                references = state[state_key]
                if references.ndim == 2:
                    references = references[None, :]
                if not batched:
                    values = values[None, :]
                converted = [
                    self._convert_to_absolute_action(
                        action=value,
                        reference_state=reference[-1],
                        action_type=action_config.type,
                        action_format=action_config.format,
                    )
                    for reference, value in zip(references, values, strict=True)
                ]
                outputs[key] = np.stack(converted, axis=0) if batched else converted[0]
        return outputs


def apply_action_clipping_policy(
    processor, action_clip_outliers: bool | None
) -> None:
    """Attach an explicit action clipping policy to a GR00T processor in place.

    When ``action_clip_outliers`` is ``None``, the processor retains upstream
    ``StateActionProcessor`` behavior unchanged.
    """
    if action_clip_outliers is None:
        return
    if type(action_clip_outliers) is not bool:
        raise TypeError("action_clip_outliers must be a boolean")
    sap = processor.state_action_processor
    if not isinstance(sap, StateActionProcessor):
        raise TypeError(f"Expected StateActionProcessor, got {type(sap).__name__}")
    sap.__class__ = ActionClippingProcessor
    sap.action_clip_outliers = action_clip_outliers
    setattr(processor, ACTION_CLIP_KEY, action_clip_outliers)


def read_action_clipping_policy(processor_dir: str | Path) -> bool | None:
    """Read a saved action clipping policy from ``processor_config.json`` if present."""
    config_path = Path(processor_dir) / "processor_config.json"
    if not config_path.is_file():
        return None
    data = json.loads(config_path.read_text())
    if ACTION_CLIP_KEY not in data:
        return None
    value = data[ACTION_CLIP_KEY]
    if type(value) is not bool:
        raise TypeError(f"Saved {ACTION_CLIP_KEY} must be a boolean")
    return value


def save_action_clipping_policy(save_path: str | Path, processor) -> None:
    """Persist an explicit action clipping policy alongside ``processor_config.json``."""
    policy = getattr(processor, ACTION_CLIP_KEY, None)
    if policy is None:
        return
    if type(policy) is not bool:
        raise TypeError("action_clip_outliers must be a boolean")
    config_path = Path(save_path) / "processor_config.json"
    data = json.loads(config_path.read_text())
    data[ACTION_CLIP_KEY] = policy
    config_path.write_text(json.dumps(data, indent=2) + "\n")
