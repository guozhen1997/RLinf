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

"""Process- and thread-safe JSONL flywheel recorder for VLM + S0 failure & contact telemetry.

Shards writes per OS process (``<stem>_pid<pid><suffix>``) and guards appends with
``fcntl.flock`` so 128+ concurrent LIBERO slot subprocesses or multi-worker Ray
actors never interleave or corrupt JSONL lines on local or shared filesystems.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rlinf.envs.robot_use.s0.protocol import S0Intent, S0StepFeedback

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]


def _pid_sharded_path(base_path: Path) -> Path:
    pid = os.getpid()
    suffix = base_path.suffix or ".jsonl"
    return base_path.with_name(f"{base_path.stem}_pid{pid}{suffix}")


class S0TelemetryRecorder:
    """Append-only PID-sharded JSONL telemetry collector for the VLM <-> S0 flywheel."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        record_all: bool = False,
        residual_threshold_cm: float = 2.0,
        shard_by_pid: bool = True,
    ) -> None:
        base = Path(path)
        self._base_path = base
        self._path = _pid_sharded_path(base) if shard_by_pid else base
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._record_all = bool(record_all)
        self._residual_threshold_cm = float(residual_threshold_cm)
        self._lock = threading.Lock()
        self._count = 0

    @property
    def base_path(self) -> Path:
        return self._base_path

    @property
    def path(self) -> Path:
        return self._path

    @property
    def count(self) -> int:
        return self._count

    def should_record(self, feedback: S0StepFeedback) -> bool:
        """Return whether ``feedback`` is worth saving for S0 hard-fault fine-tuning."""
        if self._record_all:
            return True
        return (
            feedback.is_interrupt
            or feedback.force_violation
            or feedback.slip_detected
            or feedback.residual_pos_cm >= self._residual_threshold_cm
        )

    def record(
        self,
        *,
        embodiment: str,
        cmd: Mapping[str, Any],
        intent: S0Intent,
        feedback: S0StepFeedback,
        prev_state: Mapping[str, Any] | None = None,
        curr_state: Mapping[str, Any] | None = None,
        task_meta: Mapping[str, Any] | None = None,
        sim_state: Mapping[str, Any] | None = None,
    ) -> bool:
        """Write one structured telemetry record if it passes the flywheel filter."""
        if not self.should_record(feedback):
            return False
        payload: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "pid": os.getpid(),
            "embodiment": str(embodiment),
            "cmd": dict(cmd),
            "intent": intent.to_dict(),
            "s0_metrics": feedback.to_metrics_dict(),
        }
        if prev_state is not None:
            payload["prev_state"] = dict(prev_state)
        if curr_state is not None:
            payload["curr_state"] = dict(curr_state)
        if task_meta:
            payload["task_meta"] = dict(task_meta)
        if sim_state is not None:
            payload["sim_state"] = dict(sim_state)
        line = json.dumps(payload, sort_keys=True) + "\n"
        with self._lock:
            with open(self._path, "a", encoding="utf-8") as stream:
                if _fcntl is not None:
                    _fcntl.flock(stream.fileno(), _fcntl.LOCK_EX)
                try:
                    stream.write(line)
                    stream.flush()
                finally:
                    if _fcntl is not None:
                        _fcntl.flock(stream.fileno(), _fcntl.LOCK_UN)
            self._count += 1
        return True
