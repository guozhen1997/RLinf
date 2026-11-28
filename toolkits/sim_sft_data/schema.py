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

"""Unified data schemas and SFT export format for multi-simulator VLM data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from rlinf.models.embodiment.qwen_vlm.protocol import (
    LIBERO_SCHEMA,
    ROBODOJO_SCHEMA,
    build_user_content,
    check_action,
    parse_action,
    round_state,
    system_prompt,
)

SINGLE_ARM_SCHEMA: dict[str, tuple[str, ...]] = LIBERO_SCHEMA
DUAL_ARM_SCHEMA: dict[str, tuple[str, ...]] = ROBODOJO_SCHEMA

_SYSTEM_TEMPLATE_GENERIC = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

## ENVIRONMENT

{environment}

## TASK

{instruction}
"""


@dataclass(frozen=True)
class SimSpec:
    """Static metadata describing one simulator embodiment and prompt contract."""

    sim_name: str
    action_schema: dict[str, tuple[str, ...]]
    cameras: tuple[str, ...]
    environment_description: str
    default_camera_height: int = 512
    default_camera_width: int = 512


@dataclass
class EpisodeSpec:
    """Identifies one simulator episode to collect and verify."""

    sim_name: str
    suite: str
    task_id: int
    trial_id: int
    task_name: str = ""
    seed: int = 0
    demo_path: str | None = None
    demo_key: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def episode_id(self) -> str:
        """Return a stable filesystem-safe identifier for this episode."""
        base = (
            f"{self.sim_name}__{self.suite}__t{self.task_id:03d}_tr{self.trial_id:03d}"
        )
        if self.demo_key:
            return f"{base}__{self.demo_key}"
        return base


@dataclass
class MacroTurnRecord:
    """One verified macro-action turn captured from the live simulator."""

    turn_idx: int
    state: dict[str, dict[str, float]]
    next_state: dict[str, dict[str, float]] | None
    action: dict[str, dict[str, float]]
    image_paths: list[str]
    cameras: list[str]
    outcome: str
    native_steps: int
    reward: float
    done: bool
    phase_tag: str = ""
    is_perturbed_turn: bool = False
    is_recovery_turn: bool = False
    perturbation_info: dict[str, Any] | None = None
    cot_text: str | None = None
    cot_char_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MacroTurnRecord:
        return cls(**data)


@dataclass
class CollectedEpisode:
    """One closed-loop verified episode produced by Step 1 (+ optional Step 2)."""

    episode_id: str
    sim_name: str
    suite: str
    task_id: int
    trial_id: int
    task_name: str
    instruction: str
    system_prompt: str
    action_schema: dict[str, list[str]]
    cameras: list[str]
    source_type: str
    success: bool
    total_native_steps: int
    is_recovery_episode: bool
    perturbation_turns: list[int]
    turns: list[MacroTurnRecord]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["turns"] = [turn.to_dict() for turn in self.turns]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CollectedEpisode:
        copied = dict(data)
        copied["turns"] = [MacroTurnRecord.from_dict(t) for t in copied["turns"]]
        return cls(**copied)

    def schema_tuples(self) -> dict[str, tuple[str, ...]]:
        """Return ``action_schema`` with tuple values as required by protocol."""
        return {part: tuple(qs) for part, qs in self.action_schema.items()}


@dataclass
class SFTConversationSample:
    """Exported multi-turn VLM SFT conversation ready for training and release."""

    episode_id: str
    sim_name: str
    suite: str
    task_id: int
    trial_id: int
    instruction: str
    is_recovery_episode: bool
    num_turns: int
    total_native_steps: int
    messages: list[dict[str, Any]]
    images: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_system_prompt(
    instruction: str,
    sim_spec: SimSpec,
) -> str:
    """Build the student policy system prompt matching PEAR's text protocol.

    LIBERO and RoboDojo delegate directly to ``protocol.system_prompt`` so
    prompts stay byte-identical to online RL evaluation.
    """
    if sim_spec.sim_name == "libero" and sim_spec.action_schema == LIBERO_SCHEMA:
        return system_prompt(instruction, LIBERO_SCHEMA)
    if sim_spec.sim_name == "robodojo" and sim_spec.action_schema == ROBODOJO_SCHEMA:
        return system_prompt(instruction, ROBODOJO_SCHEMA)
    return _SYSTEM_TEMPLATE_GENERIC.replace(
        "{environment}", sim_spec.environment_description.strip()
    ).replace("{instruction}", instruction)


def format_assistant_turn(
    cot_text: str,
    action: dict[str, dict[str, float]],
    schema: dict[str, tuple[str, ...]],
) -> str:
    """Format one student assistant turn ``<think>...</think>`` + fenced JSON."""
    rounded = round_state(action)
    check_action(rounded, schema)
    clean_cot = cot_text.strip()
    action_str = json.dumps(rounded)
    rendered = f"<think>\n{clean_cot}\n</think>\n\n```json\n{action_str}\n```"
    parsed = parse_action(rendered, schema)
    if parsed != rounded:
        raise ValueError(
            f"Formatted assistant turn did not round-trip: expected {rounded}, got {parsed}"
        )
    return rendered


def episode_to_sft_sample(episode: CollectedEpisode) -> SFTConversationSample:
    """Convert a CoT-annotated episode into a multi-turn SFT training sample."""
    schema = episode.schema_tuples()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": episode.system_prompt}
    ]
    all_images: list[str] = []
    for turn in episode.turns:
        if turn.cot_text is None:
            raise ValueError(
                f"Episode {episode.episode_id} turn {turn.turn_idx} is missing cot_text"
            )
        user_content = build_user_content(
            turn.state,
            turn.image_paths,
            cameras=turn.cameras,
        )
        all_images.extend(turn.image_paths)
        assistant_content = format_assistant_turn(turn.cot_text, turn.action, schema)
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})

    return SFTConversationSample(
        episode_id=episode.episode_id,
        sim_name=episode.sim_name,
        suite=episode.suite,
        task_id=episode.task_id,
        trial_id=episode.trial_id,
        instruction=episode.instruction,
        is_recovery_episode=episode.is_recovery_episode,
        num_turns=len(episode.turns),
        total_native_steps=episode.total_native_steps,
        messages=messages,
        images=all_images,
        metadata={
            "source_type": episode.source_type,
            "task_name": episode.task_name,
            "perturbation_turns": episode.perturbation_turns,
            "turn_supervision_mask": [
                not turn.is_perturbed_turn for turn in episode.turns
            ],
            "cameras": episode.cameras,
            "action_schema": episode.action_schema,
            **episode.metadata,
        },
    )
