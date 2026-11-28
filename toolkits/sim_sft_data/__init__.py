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

"""Multi-simulator VLM SFT data collection toolkit.

Builds closed-loop verified multi-turn SFT datasets for VLM-as-Policy across
heterogeneous simulators (LIBERO, ManiSkill, RoboTwin, RoboLab, RoboDojo):

1. Expert trajectory -> relative macro-action keyframe segmentation & replay.
2. Controlled perturbation injection & live failure-recovery re-planning.
3. Pure-vision hindsight CoT synthesis with anti-leakage filtering.
"""

from toolkits.sim_sft_data.adapters import (
    BaseSimDataAdapter,
    EpisodeContext,
    StepOutcome,
    Waypoint,
    get_sim_adapter,
    list_sim_adapters,
    register_sim_adapter,
)
from toolkits.sim_sft_data.cot_synthesizer import (
    CoTSynthesisConfig,
    HindsightCoTSynthesizer,
    validate_cot_text,
)
from toolkits.sim_sft_data.keyframe import (
    KeyframeConfig,
    compute_relative_action,
    segment_keyframes,
    wrap_angle_rad,
)
from toolkits.sim_sft_data.perturbation import (
    PerturbationConfig,
    PerturbationEvent,
    apply_perturbation,
)
from toolkits.sim_sft_data.schema import (
    SINGLE_ARM_SCHEMA,
    CollectedEpisode,
    EpisodeSpec,
    MacroTurnRecord,
    SFTConversationSample,
    SimSpec,
    build_system_prompt,
    format_assistant_turn,
)

__all__ = [
    "BaseSimDataAdapter",
    "CoTSynthesisConfig",
    "CollectedEpisode",
    "EpisodeContext",
    "EpisodeSpec",
    "HindsightCoTSynthesizer",
    "KeyframeConfig",
    "MacroTurnRecord",
    "PerturbationConfig",
    "PerturbationEvent",
    "SFTConversationSample",
    "SINGLE_ARM_SCHEMA",
    "SimSpec",
    "StepOutcome",
    "Waypoint",
    "apply_perturbation",
    "build_system_prompt",
    "compute_relative_action",
    "format_assistant_turn",
    "get_sim_adapter",
    "list_sim_adapters",
    "register_sim_adapter",
    "segment_keyframes",
    "validate_cot_text",
    "wrap_angle_rad",
]
