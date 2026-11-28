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

"""Base simulator adapter interface and registry for multi-sim SFT collection."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from toolkits.sim_sft_data.keyframe import KeyframeConfig
from toolkits.sim_sft_data.perturbation import PerturbationEvent
from toolkits.sim_sft_data.schema import EpisodeSpec, SimSpec


@dataclass
class Waypoint:
    """One target state in a macro-action waypoint plan."""

    target_state: dict[str, dict[str, float]]
    phase_tag: str = ""
    explicit_gripper_delta: dict[str, float] | None = None


@dataclass
class StepOutcome:
    """Result of executing one relative macro-action inside a simulator."""

    state: dict[str, dict[str, float]]
    images: list[np.ndarray]
    reward: float
    done: bool
    success: bool
    outcome: str
    native_steps: int


@dataclass
class EpisodeContext:
    """Initial observation and metadata returned when an episode is opened."""

    spec: EpisodeSpec
    instruction: str
    source_type: str
    initial_state: dict[str, dict[str, float]]
    initial_images: list[np.ndarray]
    extra: dict[str, Any] = field(default_factory=dict)


class BaseSimDataAdapter(ABC):
    """Unified simulator contract for Steps 1 and 2 of SFT data collection.

    Each simulator implements this adapter with lazy third-party imports so
    collecting data on one simulator does not require installing the others.
    """

    sim_spec: ClassVar[SimSpec]

    def __init__(
        self,
        *,
        camera_height: int | None = None,
        camera_width: int | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        self.camera_height = (
            self.sim_spec.default_camera_height
            if camera_height is None
            else int(camera_height)
        )
        self.camera_width = (
            self.sim_spec.default_camera_width
            if camera_width is None
            else int(camera_width)
        )
        self.extra_config: dict[str, Any] = dict(extra_config or {})

    @classmethod
    @abstractmethod
    def list_episodes(
        cls,
        *,
        suite: str,
        task_ids: list[int] | None = None,
        max_trials_per_task: int = 5,
        demo_dir: Path | None = None,
        seed: int = 0,
    ) -> list[EpisodeSpec]:
        """Enumerate episode specifications to collect for ``suite``."""

    @abstractmethod
    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        """Create/reset the simulator for ``spec`` and return initial obs."""

    @abstractmethod
    def plan_waypoints(
        self,
        ctx: EpisodeContext,
        keyframe_cfg: KeyframeConfig,
    ) -> list[Waypoint]:
        """Return ordered macro-action target waypoints for the open episode."""

    @abstractmethod
    def execute_macro_action(
        self,
        action: dict[str, dict[str, float]],
    ) -> StepOutcome:
        """Execute one relative macro-action and return post-action obs."""

    def plan_recovery_waypoints(
        self,
        ctx: EpisodeContext,
        current_state: dict[str, dict[str, float]],
        remaining_waypoints: list[Waypoint],
        event: PerturbationEvent,
    ) -> list[Waypoint]:
        """Re-plan waypoints from ``current_state`` after an injected perturbation.

        The default recovery strategy re-opens a prematurely closed gripper in
        place before resuming ``remaining_waypoints``. Simulators with live
        privileged object poses (such as LIBERO) override this to re-target
        moved objects dynamically.
        """
        del ctx
        recovered: list[Waypoint] = []
        if event.mode == "premature_close" and event.gripper_part is not None:
            open_target = copy.deepcopy(current_state)
            open_target[event.gripper_part]["width"] = 8.0
            recovered.append(
                Waypoint(
                    target_state=open_target,
                    phase_tag="recovery_open",
                    explicit_gripper_delta={event.gripper_part: 8.0},
                )
            )
        for idx, wp in enumerate(remaining_waypoints):
            copied = copy.deepcopy(wp)
            if idx == 0:
                copied.phase_tag = f"recovery_{copied.phase_tag or 'realign'}"
            recovered.append(copied)
        return recovered

    @abstractmethod
    def close(self) -> None:
        """Release underlying simulator resources (must be idempotent)."""


_SIM_ADAPTER_REGISTRY: dict[str, type[BaseSimDataAdapter]] = {}


def register_sim_adapter(
    name: str, adapter_cls: type[BaseSimDataAdapter]
) -> type[BaseSimDataAdapter]:
    """Register a simulator data-collection adapter under ``name``."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Simulator adapter name must be non-empty.")
    _SIM_ADAPTER_REGISTRY[key] = adapter_cls
    return adapter_cls


def get_sim_adapter(name: str) -> type[BaseSimDataAdapter]:
    """Look up a registered simulator adapter by name."""
    key = name.strip().lower()
    if key not in _SIM_ADAPTER_REGISTRY:
        available = ", ".join(sorted(_SIM_ADAPTER_REGISTRY))
        raise KeyError(
            f"Unknown simulator adapter {name!r}; available adapters: {available}"
        )
    return _SIM_ADAPTER_REGISTRY[key]


def list_sim_adapters() -> list[str]:
    """Return sorted names of all registered simulator adapters."""
    return sorted(_SIM_ADAPTER_REGISTRY)
