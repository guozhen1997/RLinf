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

"""Generalist System-0 (S0) compliant low-level runtime for Robot-Use environments.

This subpackage stays lazily decoupled from ``torch`` at import time so pure-Python
protocol validation and lightweight simulator sandboxes remain importable without GPU
dependencies.
"""

from rlinf.envs.robot_use.s0.protocol import (
    COMPLIANCE_TO_ID,
    DEFAULT_FORCE_LIMIT_N,
    EVENT_NAMES,
    S0_COMPLIANCE_MODES,
    S0_MODES,
    S0_SKILLS,
    SKILL_TO_ID,
    S0Intent,
    S0StepFeedback,
    infer_s0_intent,
    normalize_s0_mode,
    parse_s0_intent_fields,
)
from rlinf.envs.robot_use.s0.telemetry import S0TelemetryRecorder

__all__ = [
    "COMPLIANCE_TO_ID",
    "DEFAULT_FORCE_LIMIT_N",
    "EVENT_NAMES",
    "S0_COMPLIANCE_MODES",
    "S0_MODES",
    "S0_SKILLS",
    "SKILL_TO_ID",
    "S0Intent",
    "S0StepFeedback",
    "S0TelemetryRecorder",
    "infer_s0_intent",
    "normalize_s0_mode",
    "parse_s0_intent_fields",
]
