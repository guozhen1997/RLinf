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
"""GR00T N1.7 sharded single-step SFT input pipeline (aligned with RLinf PR #1861)."""

from pathlib import Path
from typing import Any

import torch
from torchdata.stateful_dataloader import StatefulDataLoader

ROBOCASA365_CAMERAS = [
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
]
ROBOCASA365_STATE_KEYS = [
    "base_position",
    "base_rotation",
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
]
ROBOCASA365_ACTION_KEYS = [
    "base_motion",
    "control_mode",
    "end_effector_position",
    "end_effector_rotation",
    "gripper_close",
]
ROBOCASA365_LANGUAGE_KEY = "annotation.human.task_description"


def build_robocasa365_modality_dict(action_horizon: int = 16) -> dict[str, dict]:
    """Return raw modality dictionary for RoboCasa365 PandaOmron LeRobot datasets."""
    return {
        "video": {"delta_indices": [0], "modality_keys": ROBOCASA365_CAMERAS},
        "state": {"delta_indices": [0], "modality_keys": ROBOCASA365_STATE_KEYS},
        "action": {
            "delta_indices": list(range(action_horizon)),
            "modality_keys": ROBOCASA365_ACTION_KEYS,
        },
        "language": {
            "delta_indices": [0],
            "modality_keys": [ROBOCASA365_LANGUAGE_KEY],
        },
    }


def resolve_modality_configs(
    tag_value: str,
    obs_converter_type: str | None = None,
    action_horizon: int | None = None,
) -> dict[str, Any]:
    """Resolve upstream MODALITY_CONFIGS or RoboCasa365 ModalityConfig objects."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.types import ModalityConfig

    if obs_converter_type == "robocasa365" or tag_value not in MODALITY_CONFIGS:
        horizon = 16 if action_horizon is None else int(action_horizon)
        raw = build_robocasa365_modality_dict(horizon)
        return {key: ModalityConfig(**spec) for key, spec in raw.items()}
    return MODALITY_CONFIGS[tag_value]


def load_gr00t_sft_processor(
    model_cfg,
    tag_value: str,
    modality_configs: dict[str, Any],
    *,
    resume_dir: str | None = None,
    action_clip_outliers: bool | None = None,
):
    """Load GR00T processor while keeping canonical model_name portable on save."""
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        redirect_qwen3_backbone_to_local,
    )

    from .action_processing import (
        apply_action_clipping_policy,
        read_action_clipping_policy,
    )

    processor_path = (
        str(Path(resume_dir) / "actor")
        if resume_dir
        else model_cfg.get("processor_path", model_cfg.model_path)
    )
    saved_policy = read_action_clipping_policy(processor_path) if resume_dir else None
    if resume_dir and action_clip_outliers is not None:
        if saved_policy != action_clip_outliers:
            raise ValueError(
                f"action_clip_outliers ({action_clip_outliers}) conflicts with "
                f"checkpoint policy ({saved_policy})"
            )
    resolved_policy = saved_policy if resume_dir else action_clip_outliers
    backbone_model_path = model_cfg.get("backbone_model_path", None)
    with redirect_qwen3_backbone_to_local(
        "nvidia/Cosmos-Reason2-2B", backbone_model_path
    ):
        processor = Gr00tN1d7Processor.from_pretrained(
            processor_path,
            modality_configs={tag_value: modality_configs},
        )
    apply_action_clipping_policy(processor, resolved_policy)
    return processor


class Gr00tSftDataLoader(StatefulDataLoader):
    """Save the training processor alongside the SFT checkpoint."""

    def save_sft_checkpoint_metadata(self, save_path: str) -> None:
        """Save the processor configured by the dataset mixture."""
        from .action_processing import save_action_clipping_policy

        self.dataset.processor.save_pretrained(save_path)
        save_action_clipping_policy(save_path, self.dataset.processor)


def build_gr00t_sft_dataloader(
    cfg, world_size: int, rank: int, data_paths: Any, eval_dataset: bool = False
):
    """Build the upstream streaming loader and retain its trained processor.

    Serves as the single-step GR00T N1.7 SFT baseline (RLinf PR #1861).
    """
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats

    if eval_dataset:
        raise NotImplementedError(
            "GR00T's streaming SFT dataset does not provide validation splits"
        )
    if cfg.runner.max_steps <= 0 or cfg.runner.max_epochs != -1:
        raise ValueError(
            "GR00T streaming SFT requires runner.max_steps > 0 and max_epochs=-1"
        )
    if world_size > 1 and not torch.distributed.is_initialized():
        raise RuntimeError(
            "GR00T distributed input sharding requires an initialized process group"
        )
    model_cfg, data_cfg = cfg.actor.model, cfg.data
    tag = EmbodimentTag(model_cfg.embodiment_tag)
    modality_configs = resolve_modality_configs(
        tag.value,
        obs_converter_type=model_cfg.get("obs_converter_type"),
        action_horizon=data_cfg.get("action_horizon"),
    )
    resume_dir = cfg.runner.get("resume_dir")
    processor = load_gr00t_sft_processor(
        model_cfg,
        tag.value,
        modality_configs,
        resume_dir=resume_dir,
        action_clip_outliers=data_cfg.get("action_clip_outliers"),
    )
    paths = [data_paths] if isinstance(data_paths, str) else list(data_paths)
    datasets = []
    sizes = []
    for path in paths:
        if data_cfg.get("format") == "physical_libero":
            from .libero import LiberoEpisodeLoader, LiberoParquetDataset

            task_names = data_cfg.get("task_names")
            reader = LiberoEpisodeLoader(Path(path), task_names)
            cache_path = Path(data_cfg.statistics_path)
            statistics_path = reader.statistics_cache_path(cache_path)
            if rank == 0:
                reader.prepare_statistics(cache_path)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            statistics = reader.load_statistics(statistics_path)
            dataset = LiberoParquetDataset(
                episode_loader=reader,
                embodiment_tag=tag,
                modality_configs=modality_configs,
                statistics=statistics,
                shard_size=data_cfg.get("shard_size", 1024),
                episode_sampling_rate=data_cfg.get("episode_sampling_rate", 1.0),
                seed=cfg.actor.seed,
                allow_padding=data_cfg.get("allow_padding", True),
            )
        else:
            if rank == 0:
                generate_stats(path)
                if tag.value in MODALITY_CONFIGS:
                    generate_rel_stats(path, tag)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            dataset = ShardedSingleStepDataset(
                dataset_path=Path(path),
                embodiment_tag=tag,
                modality_configs=modality_configs,
                video_backend=data_cfg.get("video_backend", "torchcodec"),
                shard_size=data_cfg.get("shard_size", 1024),
                episode_sampling_rate=data_cfg.get("episode_sampling_rate", 1.0),
                seed=cfg.actor.seed,
                allow_padding=data_cfg.get("allow_padding", True),
            )

        size = sum(dataset.get_shard_length(i) for i in range(len(dataset)))
        if not size:
            raise ValueError(f"GR00T SFT dataset {path} has no valid action chunks")
        datasets.append(dataset)
        sizes.append(size)

    total = sum(sizes)
    if not datasets:
        raise ValueError("GR00T SFT requires at least one training dataset")
    dataset = ShardedMixtureDataset(
        datasets=datasets,
        weights=[size / total for size in sizes],
        processor=processor,
        seed=cfg.actor.seed,
        training=True,
        num_shards_per_epoch=data_cfg.get("num_shards_per_epoch", 10000),
        override_pretraining_statistics=(
            False
            if resume_dir
            else data_cfg.get("override_pretraining_statistics", True)
        ),
    )
    processor.train()
    workers = data_cfg.get("num_workers", 4)
    if len(dataset.shard_sampling_schedule) < world_size * max(1, workers):
        raise ValueError(
            "num_shards_per_epoch must cover every distributed dataloader worker"
        )
    loader = Gr00tSftDataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        num_workers=workers,
        collate_fn=processor.collator,
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
        **({"prefetch_factor": data_cfg.get("prefetch_factor", 2)} if workers else {}),
    )
    return loader, {"num_frames": total}
