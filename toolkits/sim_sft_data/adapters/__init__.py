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

"""Simulator adapters for multi-sim VLM SFT data collection."""

from toolkits.sim_sft_data.adapters.base import (
    BaseSimDataAdapter,
    EpisodeContext,
    StepOutcome,
    Waypoint,
    get_sim_adapter,
    list_sim_adapters,
    register_sim_adapter,
)
from toolkits.sim_sft_data.adapters.libero_adapter import LiberoSimDataAdapter
from toolkits.sim_sft_data.adapters.maniskill_adapter import (
    MANISKILL_SUITES,
    ManiSkillSimDataAdapter,
    resolve_maniskill_tasks,
)
from toolkits.sim_sft_data.adapters.robodojo_adapter import (
    ROBODOJO_SUITES,
    RoboDojoSimDataAdapter,
    resolve_robodojo_tasks,
)
from toolkits.sim_sft_data.adapters.robolab_adapter import (
    ROBOLAB_SUITES,
    RoboLabSimDataAdapter,
    resolve_robolab_tasks,
)
from toolkits.sim_sft_data.adapters.robotwin_adapter import (
    ROBOTWIN_SUITES,
    RoboTwinSimDataAdapter,
    resolve_robotwin_tasks,
)

register_sim_adapter("libero", LiberoSimDataAdapter)
register_sim_adapter("maniskill", ManiSkillSimDataAdapter)
register_sim_adapter("robotwin", RoboTwinSimDataAdapter)
register_sim_adapter("robolab", RoboLabSimDataAdapter)
register_sim_adapter("robodojo", RoboDojoSimDataAdapter)

__all__ = [
    "MANISKILL_SUITES",
    "ROBODOJO_SUITES",
    "ROBOLAB_SUITES",
    "ROBOTWIN_SUITES",
    "BaseSimDataAdapter",
    "EpisodeContext",
    "LiberoSimDataAdapter",
    "ManiSkillSimDataAdapter",
    "RoboDojoSimDataAdapter",
    "RoboLabSimDataAdapter",
    "RoboTwinSimDataAdapter",
    "StepOutcome",
    "Waypoint",
    "get_sim_adapter",
    "list_sim_adapters",
    "register_sim_adapter",
    "resolve_maniskill_tasks",
    "resolve_robodojo_tasks",
    "resolve_robolab_tasks",
    "resolve_robotwin_tasks",
]
