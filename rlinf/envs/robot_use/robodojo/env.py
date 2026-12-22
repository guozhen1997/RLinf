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

"""RoboDojo cohort Robot-Use environment hosted by RLinf's unified ``EnvServer``."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional
from uuid import uuid4

from rlinf.envs.robot_use.base import RobotUseEnv, cfg_get, to_plain_dict
from rlinf.envs.robot_use.robodojo.cohort_pool import RoboDojoGroupCohortPool
from rlinf.envs.robot_use.robodojo.tools import (
    ROBODOJO_CAMERAS,
    strip_s0_fields_for_robodojo,
    synthesize_robodojo_s0_feedback,
)
from rlinf.envs.robot_use.s0.protocol import DEFAULT_FORCE_LIMIT_N, normalize_s0_mode
from rlinf.envs.robot_use.s0.telemetry import S0TelemetryRecorder

logger = logging.getLogger(__name__)

__all__ = [
    "RoboDojoRobotUseEnv",
]


def _normalize_tasks(raw: Any) -> list[str]:
    if raw is None:
        raise ValueError("RoboDojoRobotUseEnv requires 'tasks' in env_cfg.")
    if isinstance(raw, str):
        tasks = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tasks = [str(t).strip() for t in raw if str(t).strip()]
    if not tasks:
        raise ValueError(f"RoboDojoRobotUseEnv requires non-empty tasks, got {raw!r}")
    return tasks


def _load_seed_map(seeds_path: Optional[str]) -> dict[str, list[int]]:
    if not seeds_path:
        return {}
    with open(seeds_path) as stream:
        loaded = json.load(stream)
    out: dict[str, list[int]] = {}
    for name, entry in loaded.items():
        if isinstance(entry, dict) and entry.get("success_seeds"):
            out[str(name)] = [int(s) for s in entry["success_seeds"]]
        elif isinstance(entry, list):
            out[str(name)] = [int(s) for s in entry]
    return out


@dataclass
class _SharedPoolEntry:
    pool: RoboDojoGroupCohortPool
    refcount: int = 0
    start_lock: Optional[asyncio.Lock] = None
    start_task: Optional[asyncio.Task[None]] = None


class _SharedCohortPoolRegistry:
    """Process-local refcounted registry sharing one ``RoboDojoGroupCohortPool``
    across all ``RoboDojoRobotUseEnv`` slots hosted inside one ``EnvServer`` shard.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _SharedPoolEntry] = {}

    @staticmethod
    def _pool_key(
        cfg_dict: dict[str, Any],
        rank: int,
        actor_factory: Optional[Callable[..., Any]] = None,
    ) -> str:
        normalized_cfg = {
            **cfg_dict,
            "tasks": _normalize_tasks(cfg_dict.get("tasks")),
            "gpu_ids": [int(g) for g in cfg_dict.get("gpu_ids", [0])],
        }
        key_payload = {
            "rank": int(rank),
            "actor_factory_id": id(actor_factory)
            if actor_factory is not None
            else None,
            "cfg": normalized_cfg,
        }
        return json.dumps(key_payload, sort_keys=True, default=str)

    def acquire(
        self,
        cfg_dict: dict[str, Any],
        *,
        rank: int = 0,
        actor_factory: Optional[Callable[[str, int, int, dict[str, Any]], Any]] = None,
    ) -> tuple[str, _SharedPoolEntry]:
        key = self._pool_key(cfg_dict, rank, actor_factory=actor_factory)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                tasks = _normalize_tasks(cfg_dict.get("tasks"))
                gpu_ids = [int(g) for g in cfg_dict.get("gpu_ids", [0])]
                task_layouts = (
                    dict(cfg_dict["task_layouts"])
                    if cfg_dict.get("task_layouts")
                    else _load_seed_map(cfg_dict.get("seeds_path"))
                )
                raw_cohort_counts = to_plain_dict(cfg_dict.get("task_cohort_counts"))
                task_cohort_counts = (
                    {str(k): int(v) for k, v in raw_cohort_counts.items()}
                    if raw_cohort_counts
                    else None
                )
                pool = RoboDojoGroupCohortPool(
                    tasks=tasks,
                    gpu_ids=gpu_ids,
                    cohorts_per_gpu=int(cfg_dict.get("cohorts_per_gpu", 4)),
                    cohort_size=int(cfg_dict.get("cohort_size", 8)),
                    assets_path=cfg_dict.get("assets_path")
                    or os.environ.get("ROBODOJO_ASSETS_ROOT"),
                    source_root=cfg_dict.get("source_root")
                    or os.environ.get("ROBODOJO_SOURCE_ROOT"),
                    save_dir=cfg_dict.get("save_dir"),
                    task_config=to_plain_dict(cfg_dict.get("task_config")),
                    python_interpreter_path=cfg_dict.get("python_interpreter_path"),
                    png_compress_level=int(cfg_dict.get("png_compress_level", 1)),
                    eager_reset=bool(cfg_dict.get("eager_reset", False)),
                    enable_depth_tools=bool(cfg_dict.get("enable_depth_tools", True)),
                    overlay_coord_ruler=bool(cfg_dict.get("overlay_coord_ruler", True)),
                    num_layouts_per_task=int(cfg_dict.get("num_layouts_per_task", 50)),
                    task_layouts=task_layouts or None,
                    task_cohort_counts=task_cohort_counts,
                    max_actor_respawns=int(cfg_dict.get("max_actor_respawns", 3)),
                    startup_timeout_s=float(cfg_dict.get("startup_timeout_s", 300.0)),
                    request_timeout_s=float(cfg_dict.get("request_timeout_s", 300.0)),
                    actor_factory=actor_factory,
                )
                entry = _SharedPoolEntry(pool=pool, refcount=0)
                self._entries[key] = entry
            entry.refcount += 1
            return key, entry

    def detach_for_release(self, key: str) -> Optional[RoboDojoGroupCohortPool]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            entry.refcount -= 1
            if entry.refcount <= 0:
                self._entries.pop(key, None)
                return entry.pool
        return None


_SHARED_POOL_REGISTRY = _SharedCohortPoolRegistry()


class RoboDojoRobotUseEnv(RobotUseEnv):
    """Unified RLinf ``RobotUseEnv`` exposing one trajectory slot in a RoboDojo cohort.

    Hosted by ``EnvServer.from_name("robot_use_robodojo", num_slots=..., env_cfg=...)``
    with all ``num_slots`` lightweight trajectory handles inside one server shard
    sharing a single :class:`RoboDojoGroupCohortPool` (persistent Cohort-N
    subprocess workers with zero Ray dependency).

    Advertises ``group_pinned = True`` via :meth:`static_spec` so ``EnvClient``
    routes all trajectories of the same GRPO ``group_id`` deterministically to
    the same shard.
    """

    EMBODIMENT = "robodojo"
    GROUP_PINNED = True
    DEFAULT_CAMERAS = ROBODOJO_CAMERAS

    def __init__(
        self,
        cfg: Any = None,
        *,
        worker_info: Any = None,
        pool: Optional[RoboDojoGroupCohortPool] = None,
        actor_factory: Optional[Callable[[str, int, int, dict[str, Any]], Any]] = None,
    ) -> None:
        super().__init__(cfg)
        self._cfg = dict(self._raw_cfg)
        self._rank = int(getattr(worker_info, "rank", 0) or 0)
        self._owns_registry_ref = False
        self._pool_key: Optional[str] = None
        self._shared_entry: Optional[_SharedPoolEntry] = None
        if pool is not None:
            self._pool = pool
            self._start_lock: Optional[asyncio.Lock] = None
        else:
            key, entry = _SHARED_POOL_REGISTRY.acquire(
                self._cfg,
                rank=self._rank,
                actor_factory=actor_factory,
            )
            self._pool_key = key
            self._shared_entry = entry
            self._pool = entry.pool
            self._owns_registry_ref = True
            self._start_lock = None
            self._start_task: Optional[asyncio.Task[None]] = None
        self._active_session_id: Optional[str] = None
        self._release_generation: int = 0
        self._closed = False
        self._s0_mode = normalize_s0_mode(self._cfg.get("s0_mode", "off"))
        if self._s0_mode != "off":
            logger.warning(
                "RoboDojoRobotUseEnv initialized with s0_mode=%r: Isaac Sim cohort "
                "does not yet run an inline 100Hz neural S0 controller; only kinematic "
                "proxy feedback & telemetry will be emitted (force_violation stays False).",
                self._s0_mode,
            )
        self._s0_force_limit_n = float(
            self._cfg.get("s0_force_limit_n", DEFAULT_FORCE_LIMIT_N["robodojo"])
        )
        t_path = self._cfg.get("s0_telemetry_path")
        self._s0_telemetry: Optional[S0TelemetryRecorder] = (
            S0TelemetryRecorder(t_path) if t_path and self._s0_mode != "off" else None
        )
        self._last_state: Optional[dict[str, dict[str, float]]] = None
        self._active_task_meta: dict[str, Any] = {}

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        spec = super().static_spec(cfg)
        s0_mode = normalize_s0_mode(cfg_get(cfg, "s0_mode", "off"))
        spec["s0_mode"] = s0_mode
        spec["enable_s0_controls"] = bool(
            cfg_get(cfg, "enable_s0_controls", s0_mode == "intent_aware")
        )
        return spec

    @property
    def pool(self) -> RoboDojoGroupCohortPool:
        return self._pool

    async def _ensure_pool_started(self) -> None:
        if self._pool._started:
            return
        if self._shared_entry is not None:
            entry = self._shared_entry
            if entry.start_task is None or (
                entry.start_task.done() and not self._pool._started
            ):
                entry.start_task = asyncio.create_task(self._pool.start())
            task = entry.start_task
        else:
            if self._start_task is None or (
                self._start_task.done() and not self._pool._started
            ):
                self._start_task = asyncio.create_task(self._pool.start())
            task = self._start_task
        await asyncio.shield(task)

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Join the GRPO cohort barrier and return Turn 0 observation."""
        await self.on_release()
        gen = self._release_generation
        await self._ensure_pool_started()
        if self._release_generation != gen:
            raise RuntimeError("RoboDojoRobotUseEnv.reset() cancelled before open.")

        episode_spec = dict(options or {})
        if seed is not None and "layout_id" not in episode_spec:
            episode_spec["layout_id"] = int(seed)
        sid = str(episode_spec.get("session_id") or f"rd-{uuid4().hex[:12]}")
        self._active_session_id = sid
        try:
            raw = await self._pool.open_session(
                sid,
                episode_spec,
                cancelled_fn=lambda: self._release_generation != gen,
            )
        except BaseException:
            if self._active_session_id == sid:
                self._active_session_id = None
            raise
        if self._release_generation != gen:
            if self._active_session_id == sid:
                self._active_session_id = None
            await self._pool.close_session(sid)
            raise RuntimeError("RoboDojoRobotUseEnv.reset() cancelled during open.")

        cameras = list(raw.get("cameras") or ROBODOJO_CAMERAS)
        self._last_state = raw.get("state")
        self._active_task_meta = {
            "task_name": episode_spec.get("task_name"),
            "layout_id": episode_spec.get("layout_id"),
        }
        obs = {
            "instruction": raw.get("instruction"),
            "state": raw.get("state"),
            "image_data": raw.get("image_data"),
            "cameras": cameras,
            "budget_left_pct": int(raw.get("budget_left_pct", 100)),
        }
        info = {
            "embodiment": self.EMBODIMENT,
            "cameras": cameras,
            "native_budget": raw.get("native_budget"),
        }
        return obs, info

    async def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit one Robot-Use motion tool command to the cohort step barrier."""
        if self._active_session_id is None:
            raise RuntimeError("RoboDojoRobotUseEnv.step() called before reset().")
        prev_state = self._last_state
        wire_action = (
            strip_s0_fields_for_robodojo(action) if isinstance(action, dict) else action
        )
        res = await self._pool.step_session(self._active_session_id, wire_action)
        done = bool(res.get("done", False))
        success = bool(res.get("success", False))
        terminated = done and success
        truncated = done and not success
        reward = float(res.get("reward", 0.0))
        cameras = list(res.get("cameras") or ROBODOJO_CAMERAS)
        curr_state = res.get("state")
        self._last_state = curr_state
        feedback = res.get("feedback")
        s0_metrics: Optional[dict[str, Any]] = None
        if self._s0_mode != "off" and isinstance(action, dict):
            intent, s0_fb = synthesize_robodojo_s0_feedback(
                cmd=action,
                outcome=str(res.get("outcome") or ""),
                prev_state=prev_state,
                curr_state=curr_state,
                steps_executed=int(res.get("native_steps", 0)),
                default_force_limit_n=self._s0_force_limit_n,
            )
            s0_metrics = s0_fb.to_metrics_dict()
            if self._s0_mode == "intent_aware" and isinstance(feedback, dict):
                feedback = dict(feedback)
                feedback["s0"] = s0_fb.to_feedback_dict()
            if self._s0_telemetry is not None:
                await asyncio.to_thread(
                    self._s0_telemetry.record,
                    embodiment="robodojo",
                    cmd=action,
                    intent=intent,
                    feedback=s0_fb,
                    prev_state=prev_state,
                    curr_state=curr_state,
                    task_meta=self._active_task_meta,
                )
        obs = {
            "state": curr_state,
            "image_data": res.get("image_data"),
            "feedback": feedback,
            "budget_left_pct": res.get("budget_left_pct"),
            "cameras": cameras,
        }
        info = {
            "done": done,
            "success": success,
            "outcome": res.get("outcome"),
            "native_steps": int(res.get("native_steps", 0)),
            "remaining_native_budget": res.get("remaining_native_budget"),
            "budget_left_pct": res.get("budget_left_pct"),
            "env_end_reason": res.get("env_end_reason"),
            "progress_score": float(res.get("progress_score", 0.0)),
            "task_score": float(res.get("task_score", 0.0)),
            "timing": res.get("timing"),
        }
        if s0_metrics is not None:
            info["s0_metrics"] = s0_metrics
        return obs, reward, terminated, truncated, info

    async def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query (``pixel_to_3d`` / ``zoom_crop``)."""
        if self._active_session_id is None:
            return {"error": "episode_closed"}
        return await self._pool.query_session(self._active_session_id, request)

    async def on_release(self) -> None:
        """Close the active trajectory in the cohort pool, waking waiting siblings."""
        self._release_generation += 1
        sid = self._active_session_id
        self._active_session_id = None
        if sid is not None:
            await self._pool.close_session(sid)

    async def close(self) -> None:
        """Release active trajectory and shut down shared pool when last slot closes."""
        if self._closed:
            return
        self._closed = True
        try:
            await self.on_release()
        finally:
            if self._owns_registry_ref and self._pool_key is not None:
                self._owns_registry_ref = False
                pool_to_stop = _SHARED_POOL_REGISTRY.detach_for_release(self._pool_key)
                if pool_to_stop is not None:
                    await pool_to_stop.astop()
