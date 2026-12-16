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

"""RoboDojo cohort VLM-as-Policy environment hosted by RLinf's unified ``EnvServer``."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Optional
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from rlinf.agents.embodied.protocol import ROBODOJO_CAMERAS
from rlinf.envs.env import Env
from rlinf.envs.sim.robodojo.cohort_pool import RoboDojoGroupCohortPool

__all__ = [
    "RoboDojoCohortVlmEnv",
]


def _to_plain_dict(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, DictConfig):
        out = OmegaConf.to_container(cfg, resolve=True)
        return dict(out) if isinstance(out, Mapping) else {}
    if isinstance(cfg, Mapping):
        return dict(cfg)
    return dict(vars(cfg))


def _normalize_tasks(raw: Any) -> list[str]:
    if raw is None:
        raise ValueError("RoboDojoCohortVlmEnv requires 'tasks' in env_cfg.")
    if isinstance(raw, str):
        tasks = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tasks = [str(t).strip() for t in raw if str(t).strip()]
    if not tasks:
        raise ValueError(f"RoboDojoCohortVlmEnv requires non-empty tasks, got {raw!r}")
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


class _SharedCohortPoolRegistry:
    """Process-local refcounted registry sharing one ``RoboDojoGroupCohortPool``
    across all ``RoboDojoCohortVlmEnv`` slots hosted inside one ``EnvServer`` shard.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _SharedPoolEntry] = {}

    @staticmethod
    def _pool_key(cfg_dict: dict[str, Any], rank: int) -> str:
        key_payload = {
            "rank": int(rank),
            "tasks": _normalize_tasks(cfg_dict.get("tasks")),
            "gpu_ids": [int(g) for g in cfg_dict.get("gpu_ids", [0])],
            "cohorts_per_gpu": int(cfg_dict.get("cohorts_per_gpu", 4)),
            "cohort_size": int(cfg_dict.get("cohort_size", 8)),
            "save_dir": str(cfg_dict.get("save_dir", "/tmp/rlinf_robodojo_cohorts")),
            "use_mps": bool(cfg_dict.get("use_mps", False)),
            "enable_depth_tools": bool(cfg_dict.get("enable_depth_tools", True)),
            "overlay_coord_ruler": bool(cfg_dict.get("overlay_coord_ruler", True)),
            "pool_tag": cfg_dict.get("_pool_tag"),
        }
        return json.dumps(key_payload, sort_keys=True)

    def acquire(
        self,
        cfg_dict: dict[str, Any],
        *,
        rank: int = 0,
        actor_factory: Optional[Callable[[str, int, int, dict[str, Any]], Any]] = None,
    ) -> tuple[str, _SharedPoolEntry]:
        key = self._pool_key(cfg_dict, rank)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                tasks = _normalize_tasks(cfg_dict.get("tasks"))
                gpu_ids = [int(g) for g in cfg_dict.get("gpu_ids", [0])]
                base_save_dir = str(
                    cfg_dict.get("save_dir", "/tmp/rlinf_robodojo_cohorts")
                )
                rank_save_dir = os.path.join(base_save_dir, f"rank_{rank}")
                task_layouts = dict(cfg_dict.get("task_layouts") or {})
                if not task_layouts and cfg_dict.get("seeds_path"):
                    task_layouts = _load_seed_map(str(cfg_dict["seeds_path"]))
                pool = RoboDojoGroupCohortPool(
                    tasks=tasks,
                    gpu_ids=gpu_ids,
                    cohorts_per_gpu=int(cfg_dict.get("cohorts_per_gpu", 4)),
                    cohort_size=int(cfg_dict.get("cohort_size", 8)),
                    assets_path=cfg_dict.get("assets_path"),
                    source_root=cfg_dict.get("source_root"),
                    save_dir=rank_save_dir,
                    task_config=dict(cfg_dict.get("task_config") or {}),
                    python_interpreter_path=cfg_dict.get("python_interpreter_path"),
                    use_mps=bool(cfg_dict.get("use_mps", False)),
                    png_compress_level=int(cfg_dict.get("png_compress_level", 1)),
                    eager_reset=bool(cfg_dict.get("eager_reset", False)),
                    enable_depth_tools=bool(cfg_dict.get("enable_depth_tools", True)),
                    overlay_coord_ruler=bool(cfg_dict.get("overlay_coord_ruler", True)),
                    num_layouts_per_task=int(cfg_dict.get("num_layouts_per_task", 50)),
                    task_layouts=task_layouts,
                    actor_factory=actor_factory,
                )
                entry = _SharedPoolEntry(pool=pool, refcount=0)
                self._entries[key] = entry
            entry.refcount += 1
            return key, entry

    def release(self, key: str) -> None:
        pool_to_stop: Optional[RoboDojoGroupCohortPool] = None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry.refcount -= 1
            if entry.refcount <= 0:
                self._entries.pop(key, None)
                pool_to_stop = entry.pool
        if pool_to_stop is not None:
            pool_to_stop.stop()


_SHARED_POOL_REGISTRY = _SharedCohortPoolRegistry()


class RoboDojoCohortVlmEnv(Env):
    """Unified PR #2107 ``Env`` exposing one trajectory slot in a RoboDojo cohort.

    Hosted by ``EnvServer.from_name("robodojo_vlm", num_slots=..., env_cfg=...)``
    with all ``num_slots`` lightweight trajectory handles inside one server shard
    sharing a single ``RoboDojoGroupCohortPool`` (persistent Cohort-8 Isaac Sim
    Ray actors + optional CUDA MPS daemons on that node's GPUs).

    Exposes ``STATIC_SPEC["group_pinned"] = True`` on ``GET /health`` so multi-node
    clients automatically route all trajectories of the same GRPO ``group_id`` to
    the same shard.
    """

    STATIC_SPEC = {
        "embodiment": "robodojo",
        "group_pinned": True,
        "cameras": list(ROBODOJO_CAMERAS),
    }

    def __init__(
        self,
        cfg: Any = None,
        *,
        worker_info: Any = None,
        pool: Optional[RoboDojoGroupCohortPool] = None,
        actor_factory: Optional[Callable[[str, int, int, dict[str, Any]], Any]] = None,
    ) -> None:
        self._cfg = _to_plain_dict(cfg)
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
        self._active_session_id: Optional[str] = None
        self._closed = False

    @property
    def pool(self) -> RoboDojoGroupCohortPool:
        return self._pool

    def spec(self) -> dict[str, Any]:
        return dict(self.STATIC_SPEC)

    async def _ensure_pool_started(self) -> None:
        if self._pool._started:
            return
        if self._shared_entry is not None:
            if self._shared_entry.start_lock is None:
                self._shared_entry.start_lock = asyncio.Lock()
            lock = self._shared_entry.start_lock
        else:
            if self._start_lock is None:
                self._start_lock = asyncio.Lock()
            lock = self._start_lock
        async with lock:
            if not self._pool._started:
                await self._pool.start()

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Join the GRPO cohort barrier and return Turn 0 observation."""
        await self.on_release()
        await self._ensure_pool_started()
        episode_spec = dict(options or {})
        if seed is not None and "layout_id" not in episode_spec:
            episode_spec["layout_id"] = int(seed)
        sid = str(episode_spec.get("session_id") or f"rd-{uuid4().hex[:12]}")
        self._active_session_id = sid
        try:
            obs = await self._pool.open_session(sid, episode_spec)
        except BaseException:
            self._active_session_id = None
            raise
        info = {
            "embodiment": "robodojo",
            "cameras": list(obs.get("cameras") or ROBODOJO_CAMERAS),
            "native_budget": obs.get("native_budget"),
        }
        return obs, info

    async def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit one VLM motion tool command to the cohort step barrier."""
        if self._active_session_id is None:
            raise RuntimeError("RoboDojoCohortVlmEnv.step() called before reset().")
        res = await self._pool.step_session(self._active_session_id, action)
        done = bool(res.get("done", False))
        success = bool(res.get("success", False))
        terminated = done and success
        truncated = done and not success
        reward = float(res.get("reward", 0.0))
        obs = {
            "state": res.get("state"),
            "image_data": res.get("image_data"),
            "feedback": res.get("feedback"),
            "budget_left_pct": res.get("budget_left_pct"),
            "cameras": list(res.get("cameras") or ROBODOJO_CAMERAS),
        }
        info = {
            "done": done,
            "success": success,
            "outcome": res.get("outcome"),
            "native_steps": int(res.get("native_steps", 0)),
            "remaining_native_budget": res.get("remaining_native_budget"),
            "budget_left_pct": res.get("budget_left_pct"),
            "grasped": success,
            "lifted": success,
            "stagnated": False,
            "env_end_reason": res.get("env_end_reason"),
            "timing": res.get("timing"),
        }
        return obs, reward, terminated, truncated, info

    async def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query (``pixel_to_3d`` / ``zoom_crop``)."""
        if self._active_session_id is None:
            return {"error": "episode_closed"}
        return await self._pool.query_session(self._active_session_id, request)

    async def on_release(self) -> None:
        """Close the active trajectory in the cohort pool, waking waiting siblings."""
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
                _SHARED_POOL_REGISTRY.release(self._pool_key)
