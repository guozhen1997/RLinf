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

"""CLI entry point for the 5-simulator VLM SFT cold-start data pipeline.

Examples:
    # Steps 1 & 2 (LIBERO closed-loop replay + perturbation recovery)
    python -m toolkits.sim_sft_data.collect \\
        --stage replay --sim libero --suite libero_spatial \\
        --task-ids 0,1,2 --max-trials-per-task 4 --num-workers 4 \\
        --recovery-ratio 0.35 --output-dir ./out/libero_spatial

    # Step 3 (Hindsight visual CoT synthesis via SGLang Qwen3.8-27B)
    python -m toolkits.sim_sft_data.collect \\
        --stage cot --output-dir ./out/libero_spatial \\
        --sglang-url http://127.0.0.1:30000/v1 --model Qwen3.8-27B
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rlinf.utils.logging import get_logger
from toolkits.sim_sft_data.adapters import get_sim_adapter, list_sim_adapters
from toolkits.sim_sft_data.cot_synthesizer import CoTSynthesisConfig
from toolkits.sim_sft_data.keyframe import KeyframeConfig
from toolkits.sim_sft_data.perturbation import PerturbationConfig
from toolkits.sim_sft_data.pipeline import (
    ReplayConfig,
    load_collected_episodes,
    run_cot_stage,
    run_replay_collection,
)

logger = get_logger()


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-simulator VLM SFT data collection pipeline (Steps 1, 2, 3)."
    )
    parser.add_argument(
        "--stage",
        choices=("replay", "cot", "all"),
        default="all",
        help="Pipeline stage to execute: replay (Steps 1+2), cot (Step 3), or all.",
    )
    parser.add_argument(
        "--sim",
        choices=list_sim_adapters(),
        default="libero",
        help="Target simulator adapter.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="libero_spatial",
        help="Benchmark suite or task name (e.g. libero_spatial, PickCube-v1).",
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Comma-separated task IDs to collect (default: all tasks in suite).",
    )
    parser.add_argument(
        "--max-trials-per-task",
        type=int,
        default=5,
        help="Maximum trials/demos per task.",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=None,
        help="Optional directory containing HDF5 expert demonstrations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for PNG frames, verified_episodes.jsonl, and sft_dataset.jsonl.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of spawned simulator worker processes for Steps 1 & 2.",
    )
    parser.add_argument(
        "--camera-size",
        type=int,
        default=None,
        help="Optional square camera resolution override (default: adapter default).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for episode selection and perturbation sampling.",
    )
    # Step 2 perturbation flags.
    parser.add_argument(
        "--recovery-ratio",
        type=float,
        default=0.35,
        help="Fraction of episodes receiving Step 2 perturbation + recovery injection.",
    )
    parser.add_argument(
        "--disable-perturbation",
        action="store_true",
        help="Disable Step 2 perturbation injection (collect clean demos only).",
    )
    parser.add_argument(
        "--keep-failed",
        action="store_true",
        help="Keep episodes that failed closed-loop verification (for debugging only).",
    )
    # Step 3 hindsight CoT flags.
    parser.add_argument(
        "--episodes-jsonl",
        type=Path,
        default=None,
        help="Input verified_episodes.jsonl for --stage cot (default: <output-dir>/verified_episodes.jsonl).",
    )
    parser.add_argument(
        "--sglang-url",
        type=str,
        default="http://127.0.0.1:30000/v1",
        help="OpenAI-compatible SGLang / vLLM base URL for Step 3 CoT synthesis.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen3.8-27B",
        help="Model name served by the VLM endpoint.",
    )
    parser.add_argument(
        "--teacher-mode",
        choices=("direct", "native_think"),
        default="direct",
        help="Teacher CoT generation mode: direct (concise, enable_thinking=False) or native_think.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "xhigh"),
        default="low",
        help="Reasoning effort when --teacher-mode native_think is used.",
    )
    parser.add_argument(
        "--cot-concurrency",
        type=int,
        default=8,
        help="Maximum concurrent VLM requests during Step 3.",
    )
    parser.add_argument(
        "--cot-max-tokens",
        type=int,
        default=900,
        help="Max tokens per turn during Step 3 CoT synthesis.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    episodes = []
    if args.stage in ("replay", "all"):
        adapter_cls = get_sim_adapter(args.sim)
        specs = adapter_cls.list_episodes(
            suite=args.suite,
            task_ids=_parse_int_list(args.task_ids),
            max_trials_per_task=args.max_trials_per_task,
            demo_dir=args.demo_dir,
            seed=args.seed,
        )
        logger.info(
            f"Scheduled {len(specs)} episodes for sim={args.sim} suite={args.suite}"
        )
        replay_cfg = ReplayConfig(
            output_dir=args.output_dir,
            num_workers=args.num_workers,
            camera_height=args.camera_size,
            camera_width=args.camera_size,
            keep_failed=args.keep_failed,
            seed=args.seed,
            keyframe_cfg=KeyframeConfig(),
            perturbation_cfg=PerturbationConfig(
                enabled=not args.disable_perturbation,
                recovery_ratio=args.recovery_ratio,
            ),
        )
        episodes, _summary = run_replay_collection(args.sim, specs, replay_cfg)

    if args.stage in ("cot", "all"):
        if not episodes:
            jsonl_path = args.episodes_jsonl or (
                args.output_dir / "verified_episodes.jsonl"
            )
            episodes = load_collected_episodes(jsonl_path)
        cot_cfg = CoTSynthesisConfig(
            api_base=args.sglang_url,
            model=args.model,
            teacher_mode=args.teacher_mode,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.cot_max_tokens,
            concurrency=args.cot_concurrency,
        )
        run_cot_stage(episodes, args.output_dir, cot_cfg)


if __name__ == "__main__":
    main()
