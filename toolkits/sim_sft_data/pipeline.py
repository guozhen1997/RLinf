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

"""End-to-end orchestration for Steps 1, 2, and 3 of multi-sim SFT collection."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rlinf.models.embodiment.qwen_vlm.protocol import round_state
from rlinf.utils.logging import get_logger
from toolkits.sim_sft_data.adapters import (
    BaseSimDataAdapter,
    Waypoint,
    get_sim_adapter,
)
from toolkits.sim_sft_data.cot_synthesizer import (
    CoTSynthesisConfig,
    HindsightCoTSynthesizer,
)
from toolkits.sim_sft_data.keyframe import KeyframeConfig, compute_relative_action
from toolkits.sim_sft_data.perturbation import (
    PerturbationConfig,
    apply_perturbation,
    choose_perturbation_index,
)
from toolkits.sim_sft_data.schema import (
    CollectedEpisode,
    EpisodeSpec,
    MacroTurnRecord,
    SFTConversationSample,
    build_system_prompt,
)

logger = get_logger()


@dataclass
class ReplayConfig:
    """Configuration for Steps 1 & 2 (closed-loop replay + perturbation recovery)."""

    output_dir: Path
    num_workers: int = 1
    camera_height: int | None = None
    camera_width: int | None = None
    max_turns_per_episode: int = 32
    keep_failed: bool = False
    seed: int = 42
    keyframe_cfg: KeyframeConfig = field(default_factory=KeyframeConfig)
    perturbation_cfg: PerturbationConfig = field(default_factory=PerturbationConfig)
    extra_adapter_config: dict[str, Any] = field(default_factory=dict)


def _save_turn_images(
    images: list[np.ndarray],
    cameras: tuple[str, ...],
    output_dir: Path,
    episode_id: str,
    turn_idx: int,
) -> list[str]:
    ep_img_dir = output_dir / "images" / episode_id
    ep_img_dir.mkdir(parents=True, exist_ok=True)
    rel_paths: list[str] = []
    for cam, frame in zip(cameras, images):
        filename = f"turn_{turn_idx:02d}_{cam}.png"
        full_path = ep_img_dir / filename
        Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB").save(
            full_path, format="PNG"
        )
        rel_paths.append(str(full_path.relative_to(output_dir)))
    return rel_paths


def _waypoint_to_action(
    current_state: dict[str, dict[str, float]],
    waypoint: Waypoint,
    schema: dict[str, tuple[str, ...]],
) -> dict[str, dict[str, float]]:
    action = compute_relative_action(current_state, waypoint.target_state, schema)
    if waypoint.explicit_gripper_delta:
        for part, width_delta in waypoint.explicit_gripper_delta.items():
            if part in action and "width" in action[part]:
                action[part]["width"] = float(width_delta)
        action = round_state(action)
    return action


def collect_one_episode(
    adapter: BaseSimDataAdapter,
    spec: EpisodeSpec,
    replay_cfg: ReplayConfig,
    rng: random.Random,
) -> tuple[CollectedEpisode | None, str]:
    """Run Steps 1 (+ optional Step 2 perturbation/recovery) on one episode."""
    sim_spec = adapter.sim_spec
    schema = sim_spec.action_schema
    output_dir = Path(replay_cfg.output_dir)

    ctx = adapter.open_episode(spec)
    waypoints = adapter.plan_waypoints(ctx, replay_cfg.keyframe_cfg)
    if not waypoints:
        return None, "empty_waypoints"

    should_perturb = (
        replay_cfg.perturbation_cfg.enabled
        and rng.random() < replay_cfg.perturbation_cfg.recovery_ratio
    )
    perturb_idx = (
        choose_perturbation_index([wp.phase_tag for wp in waypoints], rng)
        if should_perturb
        else None
    )

    curr_state = ctx.initial_state
    curr_images = ctx.initial_images
    turns: list[MacroTurnRecord] = []
    perturbation_turns: list[int] = []
    perturbed_already = False
    recovery_turns_remaining = 0
    total_native_steps = 0
    success = False

    wp_idx = 0
    turn_idx = 0
    while wp_idx < len(waypoints) and turn_idx < replay_cfg.max_turns_per_episode:
        wp = waypoints[wp_idx]
        action = _waypoint_to_action(curr_state, wp, schema)

        is_perturbed_turn = False
        event = None
        if perturb_idx is not None and not perturbed_already and wp_idx == perturb_idx:
            action, event = apply_perturbation(
                action,
                schema,
                replay_cfg.perturbation_cfg,
                rng,
                phase_tag=wp.phase_tag,
            )
            is_perturbed_turn = True
            perturbed_already = True
            perturbation_turns.append(turn_idx)

        rel_img_paths = _save_turn_images(
            curr_images, sim_spec.cameras, output_dir, spec.episode_id, turn_idx
        )
        step_res = adapter.execute_macro_action(action)
        total_native_steps += step_res.native_steps
        success = success or step_res.success

        turns.append(
            MacroTurnRecord(
                turn_idx=turn_idx,
                state=round_state(curr_state),
                next_state=round_state(step_res.state),
                action=round_state(action),
                image_paths=rel_img_paths,
                cameras=list(sim_spec.cameras),
                outcome=step_res.outcome,
                native_steps=step_res.native_steps,
                reward=step_res.reward,
                done=step_res.done,
                phase_tag=wp.phase_tag,
                is_perturbed_turn=is_perturbed_turn,
                is_recovery_turn=(recovery_turns_remaining > 0),
                perturbation_info=event.to_dict() if event is not None else None,
            )
        )

        curr_state = step_res.state
        curr_images = step_res.images
        turn_idx += 1

        if step_res.done:
            break

        if is_perturbed_turn and event is not None:
            remaining = waypoints[wp_idx:]
            waypoints = adapter.plan_recovery_waypoints(
                ctx, curr_state, remaining, event
            )
            wp_idx = 0
            recovery_turns_remaining = 2
        else:
            wp_idx += 1
            if recovery_turns_remaining > 0:
                recovery_turns_remaining -= 1

    if not success and not replay_cfg.keep_failed:
        ep_img_dir = output_dir / "images" / spec.episode_id
        if ep_img_dir.exists():
            shutil.rmtree(ep_img_dir, ignore_errors=True)
        return (
            None,
            f"failed_replay (turns={len(turns)}, native_steps={total_native_steps})",
        )

    episode = CollectedEpisode(
        episode_id=spec.episode_id,
        sim_name=sim_spec.sim_name,
        suite=spec.suite,
        task_id=spec.task_id,
        trial_id=spec.trial_id,
        task_name=spec.task_name,
        instruction=ctx.instruction,
        system_prompt=build_system_prompt(ctx.instruction, sim_spec),
        action_schema={k: list(v) for k, v in schema.items()},
        cameras=list(sim_spec.cameras),
        source_type=ctx.source_type,
        success=success,
        total_native_steps=total_native_steps,
        is_recovery_episode=bool(perturbation_turns),
        perturbation_turns=perturbation_turns,
        turns=turns,
        metadata={"seed": spec.seed, **ctx.extra},
    )
    return episode, "ok"


def _worker_collect_chunk(
    args: tuple[str, list[EpisodeSpec], ReplayConfig, int],
) -> list[tuple[str, dict[str, Any] | None, str]]:
    sim_name, specs, replay_cfg, worker_id = args
    adapter_cls = get_sim_adapter(sim_name)
    adapter = adapter_cls(
        camera_height=replay_cfg.camera_height,
        camera_width=replay_cfg.camera_width,
        extra_config=replay_cfg.extra_adapter_config,
    )
    results: list[tuple[str, dict[str, Any] | None, str]] = []
    try:
        for spec in specs:
            ep_rng = random.Random(
                replay_cfg.seed + spec.task_id * 10007 + spec.trial_id * 97 + worker_id
            )
            try:
                episode, status = collect_one_episode(adapter, spec, replay_cfg, ep_rng)
                results.append(
                    (
                        spec.episode_id,
                        episode.to_dict() if episode is not None else None,
                        status,
                    )
                )
            except Exception as exc:
                logger.warning(
                    f"[Replay worker {worker_id}] episode {spec.episode_id} error: {exc}"
                )
                results.append((spec.episode_id, None, f"exception: {exc}"))
    finally:
        adapter.close()
    return results


def run_replay_collection(
    sim_name: str,
    specs: list[EpisodeSpec],
    replay_cfg: ReplayConfig,
) -> tuple[list[CollectedEpisode], dict[str, Any]]:
    """Collect and verify all ``specs`` using spawned worker processes."""
    output_dir = Path(replay_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_workers = max(1, min(int(replay_cfg.num_workers), max(len(specs), 1)))
    if num_workers == 1:
        raw_results = _worker_collect_chunk((sim_name, specs, replay_cfg, 0))
    else:
        chunks: list[list[EpisodeSpec]] = [[] for _ in range(num_workers)]
        for i, spec in enumerate(specs):
            chunks[i % num_workers].append(spec)
        ctx = mp.get_context("spawn")
        raw_results = []
        with ctx.Pool(processes=num_workers) as pool:
            worker_args = [
                (sim_name, chunk, replay_cfg, wid)
                for wid, chunk in enumerate(chunks)
                if chunk
            ]
            for chunk_res in pool.map(_worker_collect_chunk, worker_args):
                raw_results.extend(chunk_res)

    episodes: list[CollectedEpisode] = []
    failure_reasons: dict[str, int] = {}
    for _ep_id, ep_dict, status in raw_results:
        if ep_dict is not None:
            episodes.append(CollectedEpisode.from_dict(ep_dict))
        else:
            key = status.split(" ")[0]
            failure_reasons[key] = failure_reasons.get(key, 0) + 1

    jsonl_path = output_dir / "verified_episodes.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")

    n_recovery = sum(1 for ep in episodes if ep.is_recovery_episode)
    avg_turns = (
        sum(len(ep.turns) for ep in episodes) / len(episodes) if episodes else 0.0
    )
    avg_native = (
        sum(ep.total_native_steps for ep in episodes) / len(episodes)
        if episodes
        else 0.0
    )
    summary = {
        "sim_name": sim_name,
        "attempted_episodes": len(specs),
        "verified_episodes": len(episodes),
        "success_rate": len(episodes) / max(len(specs), 1),
        "recovery_episodes": n_recovery,
        "avg_macro_turns": round(avg_turns, 2),
        "avg_native_steps": round(avg_native, 2),
        "failure_reasons": failure_reasons,
        "verified_jsonl": str(jsonl_path),
    }
    (output_dir / "replay_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(
        f"[Replay] {sim_name}: verified {len(episodes)}/{len(specs)} episodes "
        f"({summary['success_rate']:.1%}), recovery={n_recovery}, "
        f"avg_turns={summary['avg_macro_turns']}, avg_native={summary['avg_native_steps']}"
    )
    return episodes, summary


def load_collected_episodes(jsonl_path: Path) -> list[CollectedEpisode]:
    """Load verified episodes written by ``run_replay_collection``."""
    episodes: list[CollectedEpisode] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                episodes.append(CollectedEpisode.from_dict(json.loads(line)))
    return episodes


def run_cot_stage(
    episodes: list[CollectedEpisode],
    output_dir: Path,
    cot_cfg: CoTSynthesisConfig,
) -> tuple[list[SFTConversationSample], dict[str, Any]]:
    """Run Step 3 hindsight CoT synthesis and write the final SFT dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    synthesizer = HindsightCoTSynthesizer(cot_cfg)
    samples, stats = asyncio.run(
        synthesizer.synthesize_episodes(episodes, image_root=output_dir)
    )

    sft_path = output_dir / "sft_dataset.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")

    cot_chars = [
        turn.cot_char_count
        for ep in episodes
        for turn in ep.turns
        if turn.cot_text is not None
    ]
    stats["avg_cot_chars_per_turn"] = (
        round(sum(cot_chars) / len(cot_chars), 1) if cot_chars else 0.0
    )
    stats["sft_dataset_jsonl"] = str(sft_path)
    (output_dir / "cot_summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(
        f"[CoT] accepted {stats['accepted_episodes']}/{stats['total_episodes']} "
        f"episodes ({stats['accepted_turns']}/{stats['total_turns']} turns), "
        f"avg_cot_chars={stats['avg_cot_chars_per_turn']}"
    )
    return samples, stats
