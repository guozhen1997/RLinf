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
"""Full-horizon and boundary-balanced episode sequence sampling for RoboTTT SFT."""

import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader

from .dataloader import load_gr00t_sft_processor, resolve_modality_configs

VALID_WINDOW_MODES = {"full_episode", "balanced_window"}
VALID_TERMINAL_PAD_MODES = {"mask", "repeat"}


def sample_seed(seed: int, epoch: int, episode: int, purpose: int = 0) -> int:
    """Derive a deterministic 32-bit seed from (seed, epoch, episode, purpose)."""
    return int(
        np.random.SeedSequence([seed, epoch, episode, purpose]).generate_state(1)[0]
    )


def sample_episode_anchors(
    length: int,
    episode: int,
    epoch: int,
    seed: int,
    stride: int = 8,
    max_anchors: int = 256,
    *,
    window_mode: str = "full_episode",
) -> np.ndarray:
    """Sample ordered anchor indices along an episode with uniform head-to-tail coverage.

    Every frame in ``[0, length - 1]`` (including the terminal frame ``length - 1``)
    is sampled with identical probability across epochs:

    - ``full_episode`` (default): Sample a uniform phase in ``[0, stride - 1]``
      and step across the entire episode. When an episode exceeds ``max_anchors``,
      fall back to boundary-balanced slicing so head, middle, and tail remain uniform.
    - ``balanced_window``: Apply boundary-balanced slicing over the phase-aligned
      grid by drawing ``window_start`` uniformly from ``[-(max_anchors - 1), len(grid) - 1]``
      and intersecting with ``[0, len(grid))``. Every grid element belongs to
      exactly ``max_anchors`` equally likely windows, eliminating triangular
      boundary under-sampling.
    """
    if window_mode not in VALID_WINDOW_MODES:
        raise ValueError(
            f"Unsupported window_mode {window_mode!r}; expected one of {sorted(VALID_WINDOW_MODES)}"
        )
    if stride <= 0 or max_anchors <= 0:
        raise ValueError("stride and max_anchors must be positive integers")
    if length < 1:
        raise ValueError(f"Episode {episode} must have at least 1 frame; got {length}")

    rng = np.random.default_rng(sample_seed(seed, epoch, episode))
    phase = int(rng.integers(min(stride, length)))
    grid = np.arange(phase, length, stride, dtype=np.int64)

    if len(grid) <= max_anchors:
        return grid

    window_start = int(rng.integers(-(max_anchors - 1), len(grid)))
    lo = max(0, window_start)
    hi = min(len(grid), window_start + max_anchors)
    return grid[lo:hi]


class PackedEpisodeSampler(Sampler):
    """Infinite rank-sharded episode sampler with exact epoch permutation and resume.

    When ``episode_lengths`` and ``bucket_size`` (> 1) are provided, each epoch
    groups episodes of similar lengths into buckets of size ``bucket_size``,
    shuffles within each bucket, and shuffles the bucket order. Every episode
    still appears exactly once per epoch while minimizing cross-rank padding.
    """

    def __init__(
        self,
        size: int,
        seed: int,
        rank: int,
        world_size: int,
        *,
        episode_lengths: list[int] | None = None,
        bucket_size: int | None = None,
    ):
        if size <= 0 or world_size <= 0:
            raise ValueError("Episode count and world_size must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        if episode_lengths is not None and len(episode_lengths) != size:
            raise ValueError("episode_lengths must match episode count")
        self.size = size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.episode_lengths = (
            [int(x) for x in episode_lengths] if episode_lengths is not None else None
        )
        self.bucket_size = (
            int(bucket_size)
            if bucket_size is not None and int(bucket_size) > 1
            else None
        )

    def __iter__(self):
        return _PackedEpisodeIterator(self)

    def state_dict(self) -> dict:
        return {
            "size": self.size,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "bucket_size": self.bucket_size,
        }

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        # Allow resuming checkpoints saved before bucket_size existed.
        if "bucket_size" not in state and expected["bucket_size"] is None:
            expected = {k: v for k, v in expected.items() if k != "bucket_size"}
        if state != expected:
            raise ValueError("PackedEpisodeSampler identity changed on resume")


class _PackedEpisodeIterator:
    def __init__(self, sampler: PackedEpisodeSampler):
        self.sampler = sampler
        self.cursor = 0
        self.cached_epoch = -1
        self.order: list[int] = []

    def __iter__(self):
        return self

    def _build_epoch_order(self, epoch: int) -> list[int]:
        s = self.sampler
        rng = np.random.default_rng(sample_seed(s.seed, epoch, 0, 1))
        if s.episode_lengths is None or s.bucket_size is None:
            return rng.permutation(s.size).tolist()
        # Tie-break equal lengths randomly each epoch, bucket by length aligned
        # to global step boundaries, then shuffle both inside and across buckets.
        tie_break = rng.random(s.size)
        sorted_indices = sorted(
            range(s.size), key=lambda idx: (s.episode_lengths[idx], tie_break[idx])
        )
        lead = (-epoch * s.size) % s.bucket_size
        full_start = 0
        lead_bucket = []
        if lead:
            # Take the leading partial step from a randomly chosen contiguous
            # length slice so every subsequent full bucket aligns cleanly to a step.
            lead_offset = int(rng.integers(0, max(1, s.size - lead + 1)))
            lead_bucket = sorted_indices[lead_offset : lead_offset + lead]
            remaining = (
                sorted_indices[:lead_offset] + sorted_indices[lead_offset + lead :]
            )
            rng.shuffle(lead_bucket)
        else:
            remaining = sorted_indices
        buckets = [
            remaining[i : i + s.bucket_size]
            for i in range(full_start, len(remaining), s.bucket_size)
        ]
        full_buckets = [b for b in buckets if len(b) == s.bucket_size]
        tail_buckets = [b for b in buckets if len(b) < s.bucket_size]
        for bucket in full_buckets:
            rng.shuffle(bucket)
        for bucket in tail_buckets:
            rng.shuffle(bucket)
        full_perm = rng.permutation(len(full_buckets)).tolist()
        ordered = list(lead_bucket)
        for b_idx in full_perm:
            ordered.extend(full_buckets[b_idx])
        for bucket in tail_buckets:
            ordered.extend(bucket)
        return ordered

    def __next__(self) -> tuple[int, int]:
        s = self.sampler
        position = self.cursor * s.world_size + s.rank
        epoch, offset = divmod(position, s.size)
        if epoch != self.cached_epoch:
            self.order = self._build_epoch_order(epoch)
            self.cached_epoch = epoch
        self.cursor += 1
        return epoch, int(self.order[offset])

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        cursor = state["cursor"]
        if type(cursor) is not int or cursor < 0:
            raise ValueError("Sampler cursor must be a nonnegative integer")
        self.cursor = cursor
        self.cached_epoch = -1


@contextmanager
def deterministic_augmentation(seed: int, processor):
    """Make image augmentation independent of worker count and prefetch order."""
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if hasattr(processor.train_image_transform, "set_random_seed"):
            processor.train_image_transform.set_random_seed(seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


class Gr00tSequenceDataset(Dataset):
    """Ordered episode-sequence dataset with terminal padding and masked supervision."""

    def __init__(
        self,
        *,
        episode_loader,
        processor,
        embodiment_tag,
        modality_configs: dict[str, Any],
        action_horizon: int,
        stride: int,
        max_anchors: int,
        seed: int,
        window_mode: str = "full_episode",
        terminal_action_pad_mode: str = "mask",
        consistent_sequence_augmentation: bool = True,
    ):
        if window_mode not in VALID_WINDOW_MODES:
            raise ValueError(f"Unsupported window_mode: {window_mode!r}")
        if terminal_action_pad_mode not in VALID_TERMINAL_PAD_MODES:
            raise ValueError(
                f"Unsupported terminal_action_pad_mode: {terminal_action_pad_mode!r}"
            )
        self.episode_loader = episode_loader
        self.processor = processor
        self.embodiment_tag = embodiment_tag
        self.modality_configs = modality_configs
        self.action_horizon = int(action_horizon)
        self.stride = int(stride)
        self.max_anchors = int(max_anchors)
        self.seed = int(seed)
        self.window_mode = window_mode
        self.terminal_action_pad_mode = terminal_action_pad_mode
        self.consistent_sequence_augmentation = bool(consistent_sequence_augmentation)
        self.episode_lengths = list(episode_loader.episode_lengths)
        if hasattr(episode_loader, "episodes_metadata"):
            self.episode_ids = [
                row["episode_index"] for row in episode_loader.episodes_metadata
            ]
        elif hasattr(episode_loader, "episodes"):
            self.episode_ids = [row["episode_index"] for row in episode_loader.episodes]
        else:
            self.episode_ids = list(range(len(self.episode_lengths)))

    def __len__(self) -> int:
        return len(self.episode_ids)

    def describe(self, index: tuple[int, int]) -> dict:
        epoch, row = index
        episode = self.episode_ids[row]
        length = self.episode_lengths[row]
        anchors = sample_episode_anchors(
            length=length,
            episode=episode,
            epoch=epoch,
            seed=self.seed,
            stride=self.stride,
            max_anchors=self.max_anchors,
            window_mode=self.window_mode,
        )
        return {
            "epoch": epoch,
            "row": row,
            "episode": episode,
            "episode_length": length,
            "anchors": anchors.tolist(),
            "valid": len(anchors),
            "augmentation_seed": sample_seed(self.seed, epoch, episode, 2),
        }

    def __getitem__(self, index: tuple[int, int] | int) -> dict:
        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
        from gr00t.data.types import MessageType

        if isinstance(index, int):
            index = (0, index)
        description = self.describe(index)
        episode = self.episode_loader[index[1]]
        episode_length = self.episode_lengths[index[1]]
        if len(episode) != episode_length:
            raise ValueError("Metadata and decoded episode length differ")

        steps = []
        aug_seed = description["augmentation_seed"]
        if self.consistent_sequence_augmentation:
            for anchor in description["anchors"]:
                with deterministic_augmentation(aug_seed, self.processor):
                    step = self._extract_and_process(
                        episode,
                        int(anchor),
                        episode_length,
                        extract_step_data,
                        MessageType,
                    )
                steps.append(step)
        else:
            with deterministic_augmentation(aug_seed, self.processor):
                for anchor in description["anchors"]:
                    step = self._extract_and_process(
                        episode,
                        int(anchor),
                        episode_length,
                        extract_step_data,
                        MessageType,
                    )
                    steps.append(step)

        n = len(steps)
        # Duplicate final payload only to keep tensor shapes uniform across ranks.
        # Separate boolean masks prevent padding from affecting loss, memory, or RoPE.
        steps.extend([steps[-1]] * (self.max_anchors - n))
        valid = torch.arange(self.max_anchors) < n
        return {
            "steps": steps,
            "anchor_valid": valid,
            "supervision": valid.clone(),
            "description": description,
        }

    def _extract_and_process(
        self, episode, anchor: int, episode_length: int, extract_step_data, message_type
    ) -> dict:
        content = extract_step_data(
            episode,
            anchor,
            self.modality_configs,
            self.embodiment_tag,
            allow_padding=True,
        )
        step = self.processor(
            [{"type": message_type.EPISODE_STEP.value, "content": content}]
        )
        remaining = min(self.action_horizon, episode_length - anchor)
        if self.terminal_action_pad_mode == "mask" and remaining < self.action_horizon:
            step["action_mask"] = step["action_mask"].clone()
            step["action_mask"][remaining:, :] = 0
        return step


class Gr00tSequenceCollator:
    """Collate variable-length masked anchor sequences into aligned [B*T, ...] tensors."""

    def __init__(self, processor):
        self.collator = processor.collator

    def __call__(self, samples: list[dict]) -> dict:
        b, t = len(samples), len(samples[0]["steps"])
        output = dict(
            self.collator([s for sample in samples for s in sample["steps"]])["inputs"]
        )
        # Reshape flattened Qwen-VL image patches so segment slicing stays aligned.
        for key in ("pixel_values", "image_grid_thw"):
            if key in output:
                tensor = output[key]
                if tensor.shape[0] % (b * t):
                    raise ValueError(
                        f"{key} cannot be divided into aligned observations"
                    )
                output[key] = tensor.reshape(b * t, -1, *tensor.shape[1:])
        output["anchor_valid"] = torch.stack([x["anchor_valid"] for x in samples])
        output["supervision"] = torch.stack([x["supervision"] for x in samples])
        output["denominator"] = (
            (output["anchor_valid"] & output["supervision"])
            .sum(1)
            .float()
            .clamp_min(1.0)
        )
        output["descriptions"] = [x["description"] for x in samples]
        return output


def slice_sequence_segment(
    batch: dict, start: int, end: int, device: torch.device
) -> dict:
    """Slice TBPTT segment ``[start, end)`` from a collated sequence batch onto device."""
    b, t = batch["anchor_valid"].shape
    output = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key in {"anchor_valid", "supervision"}:
            value = value[:, start:end]
        elif key != "denominator":
            value = value.reshape(b, t, *value.shape[1:])[:, start:end].flatten(0, 1)
            if key in {"pixel_values", "image_grid_thw"}:
                value = value.flatten(0, 1)
        output[key] = value.to(device, non_blocking=True)
    return output


class Gr00tSequenceDataLoader(StatefulDataLoader):
    """Save the trained processor alongside RoboTTT SFT checkpoints (PR #1861 format)."""

    def save_sft_checkpoint_metadata(self, save_path: str) -> None:
        self.dataset.processor.save_pretrained(save_path)


def build_gr00t_sequence_dataloader(
    cfg, world_size: int, rank: int, data_paths: Any = None, eval_dataset: bool = False
):
    """Build the ordered full-episode sequence dataloader for RoboTTT SFT."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats

    if eval_dataset:
        raise NotImplementedError(
            "GR00T sequence SFT does not provide a separate validation dataloader"
        )
    model_cfg, data_cfg = cfg.actor.model, cfg.data
    seq_cfg = data_cfg.robottt
    action_horizon = int(seq_cfg.get("action_horizon", 16))
    tag = EmbodimentTag(model_cfg.embodiment_tag)
    modality_configs = resolve_modality_configs(
        tag.value,
        obs_converter_type=model_cfg.get("obs_converter_type"),
        action_horizon=action_horizon,
    )
    resume_dir = cfg.runner.get("resume_dir")
    processor = load_gr00t_sft_processor(
        model_cfg,
        tag.value,
        modality_configs,
        resume_dir=resume_dir,
    )

    resolved_path = data_paths if data_paths is not None else data_cfg.train_data_paths
    if isinstance(resolved_path, (list, tuple)):
        if len(resolved_path) != 1:
            raise ValueError(
                "Sequence dataloader currently expects a single dataset path"
            )
        resolved_path = resolved_path[0]

    if data_cfg.get("format") == "physical_libero":
        from .libero import LiberoEpisodeLoader

        episode_loader = LiberoEpisodeLoader(
            Path(resolved_path), data_cfg.get("task_names")
        )
        cache_path = Path(data_cfg.statistics_path)
        statistics_path = episode_loader.statistics_cache_path(cache_path)
        if rank == 0:
            episode_loader.prepare_statistics(cache_path)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        statistics = episode_loader.load_statistics(statistics_path)
    else:
        if rank == 0:
            generate_stats(resolved_path)
            if tag.value in MODALITY_CONFIGS:
                generate_rel_stats(resolved_path, tag)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        episode_loader = LeRobotEpisodeLoader(
            resolved_path,
            modality_configs,
            video_backend=data_cfg.get("video_backend", "torchcodec"),
        )
        statistics = episode_loader.get_dataset_statistics()

    if not resume_dir and data_cfg.get("override_pretraining_statistics", True):
        processor.set_statistics({tag.value: statistics}, override=True)
    processor.train()

    dataset = Gr00tSequenceDataset(
        episode_loader=episode_loader,
        processor=processor,
        embodiment_tag=tag,
        modality_configs=modality_configs,
        action_horizon=action_horizon,
        stride=int(seq_cfg.stride),
        max_anchors=int(seq_cfg.max_anchors),
        seed=int(cfg.actor.seed),
        window_mode=seq_cfg.get("window_mode", "full_episode"),
        terminal_action_pad_mode=seq_cfg.get("terminal_action_pad_mode", "mask"),
        consistent_sequence_augmentation=bool(
            seq_cfg.get("consistent_sequence_augmentation", True)
        ),
    )
    expected_episodes = data_cfg.get("expected_episodes")
    if expected_episodes is not None and len(dataset) != int(expected_episodes):
        raise ValueError(f"Expected {expected_episodes} episodes, found {len(dataset)}")

    workers = int(data_cfg.get("num_workers", 2))
    kwargs = (
        {"prefetch_factor": int(data_cfg.get("prefetch_factor", 1))} if workers else {}
    )
    micro_batch_size = int(cfg.actor.micro_batch_size)
    length_bucketed = bool(seq_cfg.get("length_bucketed", False))
    bucket_size = (
        int(seq_cfg.get("length_bucket_size", world_size * micro_batch_size))
        if length_bucketed
        else None
    )
    generator = torch.Generator().manual_seed(int(cfg.actor.seed) + rank)
    loader = Gr00tSequenceDataLoader(
        dataset,
        batch_size=micro_batch_size,
        sampler=PackedEpisodeSampler(
            len(dataset),
            int(cfg.actor.seed),
            rank,
            world_size,
            episode_lengths=dataset.episode_lengths if length_bucketed else None,
            bucket_size=bucket_size,
        ),
        collate_fn=Gr00tSequenceCollator(processor),
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=generator,
        drop_last=False,
        **kwargs,
    )
    return loader, {
        "num_episodes": len(dataset),
        "episode_lengths": dataset.episode_lengths,
    }
