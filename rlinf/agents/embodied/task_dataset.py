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

"""Task/trial dataset exposing embodied benchmark episodes to RolloutBuffer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from torch.utils.data import Dataset

from rlinf.agents.embodied.protocol import mirror_instruction

_MIXED_EMBODIMENTS = frozenset({"mixed", "libero+robodojo", "libero_robodojo"})


@dataclass
class EmbodiedTaskItem:
    """Dataset item shaped for ``rlinf.data.datasets.reasoning.collate_fn``."""

    prompt: list[int]
    length: int
    idx: int
    answer: str
    solution: Optional[str] = None
    image_data: Optional[list[Any]] = None
    prompt_text: Optional[str] = None
    meta: Optional[dict[str, Any]] = None
    multi_modal_inputs: Optional[dict[str, Any]] = None


def build_libero_task_specs(
    task_suite_name: str,
    *,
    task_id_filter: Optional[list[int]] = None,
    specific_reset_id: Optional[int] = None,
    embodiment: str = "libero",
) -> list[dict[str, Any]]:
    """Enumerate ``(task_id, trial_id, reset_state_id)`` specs from a LIBERO suite."""
    from rlinf.envs.sim.libero.libero_env import _init_libero
    from rlinf.envs.sim.libero.utils import get_benchmark_overridden

    _init_libero()
    suite = get_benchmark_overridden(task_suite_name)()
    source_suites = getattr(suite, "task_suite_names", None)
    num_tasks = suite.get_num_tasks()
    allowed_tasks = (
        {int(tid) for tid in task_id_filter}
        if task_id_filter is not None
        else set(range(num_tasks))
    )
    for tid in allowed_tasks:
        if tid < 0 or tid >= num_tasks:
            raise ValueError(
                f"task_id {tid} in task_id_filter is out of range [0, {num_tasks - 1}]"
            )

    specs: list[dict[str, Any]] = []
    global_reset_id = 0
    for task_id in range(num_tasks):
        task = suite.get_task(task_id)
        num_trials = len(suite.get_task_init_states(task_id))
        source_suite = (
            str(source_suites[task_id])
            if source_suites is not None and task_id < len(source_suites)
            else str(task_suite_name)
        )
        instruction = mirror_instruction(str(task.language))
        for trial_id in range(num_trials):
            reset_state_id = global_reset_id
            global_reset_id += 1
            if task_id not in allowed_tasks:
                continue
            if specific_reset_id is not None and reset_state_id != int(
                specific_reset_id
            ):
                continue
            specs.append(
                {
                    "embodiment": embodiment,
                    "task_suite_name": str(task_suite_name),
                    "source_suite": source_suite,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "reset_state_id": reset_state_id,
                    "instruction": instruction,
                }
            )
    if not specs:
        raise ValueError(
            f"EmbodiedTaskDataset matched 0 episodes for suite={task_suite_name!r}, "
            f"task_id_filter={task_id_filter!r}, specific_reset_id={specific_reset_id!r}"
        )
    return specs


def _normalize_task_list(tasks: str | Sequence[str]) -> list[str]:
    if isinstance(tasks, str):
        return [t.strip() for t in tasks.split(",") if t.strip()]
    return [str(t).strip() for t in tasks if str(t).strip()]


def load_robodojo_seed_map(seeds_path: Optional[str]) -> dict[str, list[int]]:
    """Load optional per-task valid layout IDs from a RoboDojo seeds JSON file."""
    seed_map: dict[str, list[int]] = {}
    if seeds_path is None:
        return seed_map
    with open(seeds_path) as stream:
        loaded = json.load(stream)
    for name, entry in loaded.items():
        if isinstance(entry, dict) and entry.get("success_seeds"):
            seed_map[str(name)] = [int(s) for s in entry["success_seeds"]]
        elif isinstance(entry, list):
            seed_map[str(name)] = [int(s) for s in entry]
    return seed_map


def build_robodojo_task_specs(
    task_suite_name: str | Sequence[str],
    *,
    seeds_path: Optional[str] = None,
    num_layouts_per_task: int = 50,
    specific_reset_id: Optional[int] = None,
    embodiment: str = "robodojo",
) -> list[dict[str, Any]]:
    """Enumerate ``(task_name, layout_id, reset_state_id)`` specs for RoboDojo."""
    task_names = _normalize_task_list(task_suite_name)
    if not task_names:
        raise ValueError(
            f"RoboDojo task list must contain at least one task, got {task_suite_name!r}"
        )
    seed_map = load_robodojo_seed_map(seeds_path)

    specs: list[dict[str, Any]] = []
    global_reset_id = 0
    for task_idx, task_name in enumerate(task_names):
        layouts = seed_map.get(task_name) or list(range(int(num_layouts_per_task)))
        for trial_id, layout_id in enumerate(layouts):
            reset_state_id = global_reset_id
            global_reset_id += 1
            if specific_reset_id is not None and reset_state_id != int(
                specific_reset_id
            ):
                continue
            specs.append(
                {
                    "embodiment": embodiment,
                    "task_name": task_name,
                    "task_id": task_idx,
                    "trial_id": trial_id,
                    "layout_id": int(layout_id),
                    "reset_state_id": reset_state_id,
                }
            )
    if not specs:
        raise ValueError(
            f"EmbodiedTaskDataset matched 0 RoboDojo episodes for "
            f"task_suite_name={task_suite_name!r}, specific_reset_id={specific_reset_id!r}"
        )
    return specs


def _interleave_specs(
    primary: list[dict[str, Any]], secondary: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Deterministically interleave two spec lists in proportion to their lengths."""
    if not primary:
        return list(secondary)
    if not secondary:
        return list(primary)
    total = len(primary) + len(secondary)
    out: list[dict[str, Any]] = []
    i = j = 0
    for step in range(total):
        target_secondary = int(round((step + 1) * len(secondary) / total))
        if j < len(secondary) and (i >= len(primary) or j < target_secondary):
            out.append(secondary[j])
            j += 1
        else:
            out.append(primary[i])
            i += 1
    return out


def build_mixed_task_specs(
    *,
    libero_task_suite_name: str,
    robodojo_tasks: str | Sequence[str],
    robodojo_mix_ratio: Optional[float] = None,
    task_id_filter: Optional[list[int]] = None,
    seeds_path: Optional[str] = None,
    num_layouts_per_task: int = 50,
    specific_reset_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Combine LIBERO and RoboDojo episode specs with optional ratio balancing.

    When ``robodojo_mix_ratio`` is set in ``(0, 1)``, upsamples whichever side
    is smaller so the dataset proportions match the requested RoboDojo ratio
    without dropping any task or layout from either benchmark.
    """
    libero_specs = build_libero_task_specs(
        libero_task_suite_name,
        task_id_filter=task_id_filter,
        specific_reset_id=specific_reset_id,
        embodiment="libero",
    )
    robodojo_specs = build_robodojo_task_specs(
        robodojo_tasks,
        seeds_path=seeds_path,
        num_layouts_per_task=num_layouts_per_task,
        specific_reset_id=None,
        embodiment="robodojo",
    )

    if robodojo_mix_ratio is not None:
        ratio = float(robodojo_mix_ratio)
        if not (0.0 < ratio < 1.0):
            raise ValueError(
                f"robodojo_mix_ratio must be strictly between 0 and 1, got {ratio!r}"
            )
        n_lib = len(libero_specs)
        n_rd = len(robodojo_specs)
        # Target n_rd_out / (n_lib_out + n_rd_out) ≈ ratio without dropping specs.
        target_rd = max(n_rd, int(round(n_lib * ratio / (1.0 - ratio))))
        target_lib = max(n_lib, int(round(target_rd * (1.0 - ratio) / ratio)))
        lib_expanded = (libero_specs * math.ceil(target_lib / n_lib))[:target_lib]
        rd_expanded = (robodojo_specs * math.ceil(target_rd / n_rd))[:target_rd]
        return _interleave_specs(lib_expanded, rd_expanded)

    return _interleave_specs(libero_specs, robodojo_specs)


class EmbodiedTaskDataset(Dataset):
    """PyTorch Dataset of embodied episode specifications for RolloutBuffer.

    Supports pure LIBERO, pure RoboDojo, and mixed LIBERO + RoboDojo Stage 3
    training runs. Each item encodes the episode specification (including its
    per-episode ``embodiment``) as JSON in ``answer`` and carries a 1-token
    placeholder ``prompt`` so ``RolloutBufferWorker`` can issue, filter, and
    admit embodied groups identically to text agentic tasks.
    """

    def __init__(
        self,
        *,
        task_suite_name: str | Sequence[str] = "libero_gso",
        embodiment: str = "libero",
        robodojo_tasks: Optional[str | Sequence[str]] = None,
        robodojo_mix_ratio: Optional[float] = None,
        task_id_filter: Optional[list[int]] = None,
        specific_reset_id: Optional[int] = None,
        seeds_path: Optional[str] = None,
        num_layouts_per_task: int = 50,
        specs: Optional[list[dict[str, Any]]] = None,
        min_size: int = 1,
    ) -> None:
        emb = str(embodiment).strip().lower()
        if specs is not None:
            if not specs:
                raise ValueError("specs must be non-empty when provided explicitly")
            base_specs = [dict(spec) for spec in specs]
        elif emb in _MIXED_EMBODIMENTS or (
            robodojo_tasks is not None and emb == "libero"
        ):
            if robodojo_tasks is None:
                raise ValueError(
                    f"embodiment={embodiment!r} requires robodojo_tasks to be configured"
                )
            base_specs = build_mixed_task_specs(
                libero_task_suite_name=str(task_suite_name),
                robodojo_tasks=robodojo_tasks,
                robodojo_mix_ratio=robodojo_mix_ratio,
                task_id_filter=task_id_filter,
                seeds_path=seeds_path,
                num_layouts_per_task=num_layouts_per_task,
                specific_reset_id=specific_reset_id,
            )
        elif emb == "robodojo":
            rd_tasks = robodojo_tasks if robodojo_tasks is not None else task_suite_name
            base_specs = build_robodojo_task_specs(
                rd_tasks,
                seeds_path=seeds_path,
                num_layouts_per_task=num_layouts_per_task,
                specific_reset_id=specific_reset_id,
                embodiment="robodojo",
            )
        else:
            base_specs = build_libero_task_specs(
                str(task_suite_name),
                task_id_filter=task_id_filter,
                specific_reset_id=specific_reset_id,
                embodiment=emb,
            )

        self.robodojo_task_layouts: dict[str, list[int]] = {}
        for spec in base_specs:
            if str(spec.get("embodiment", "")).lower() == "robodojo":
                tname = str(spec["task_name"])
                lid = int(spec.get("layout_id", spec.get("reset_state_id", 0)))
                layouts = self.robodojo_task_layouts.setdefault(tname, [])
                if lid not in layouts:
                    layouts.append(lid)

        self._specs: list[dict[str, Any]] = list(base_specs)
        # Ensure StatefulDataLoader(drop_last=True) always has at least one batch,
        # even for single-task smoke configs where len(base_specs) < batch_size.
        target_size = max(int(min_size), 1)
        while len(self._specs) < target_size:
            self._specs.extend(base_specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __getitem__(self, idx: int) -> EmbodiedTaskItem:
        spec = self._specs[idx]
        return EmbodiedTaskItem(
            prompt=[0],
            length=1,
            idx=idx,
            answer=json.dumps(spec, sort_keys=True),
            meta=spec,
        )
