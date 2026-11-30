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
"""Unit tests for the refactored RoboTTT sampling, TTT core, and GR00T integration."""

import ast
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def _import_sample_episode_anchors():
    if torch is not None:
        from rlinf.data.datasets.gr00t.sequence import sample_episode_anchors

        return sample_episode_anchors
    # Pure-NumPy verification fallback when torch is absent locally.
    source = (
        Path(__file__).resolve().parents[2] / "rlinf/data/datasets/gr00t/sequence.py"
    ).read_text()
    tree = ast.parse(source)
    selected = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "VALID_WINDOW_MODES"
                for t in node.targets
            )
        )
        or (
            isinstance(node, ast.FunctionDef)
            and node.name in {"sample_seed", "sample_episode_anchors"}
        )
    ]
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {"np": np}
    exec(compile(module, "<sequence_subset>", "exec"), namespace)
    return namespace["sample_episode_anchors"]


class TestEpisodeAnchorSampling(unittest.TestCase):
    def setUp(self):
        self.sample_episode_anchors = _import_sample_episode_anchors()

    def test_full_episode_covers_every_frame_uniformly_including_terminal(self):
        length, stride, max_anchors = 1200, 8, 256
        counts = np.zeros(length, dtype=np.int64)
        epochs = 4000
        for epoch in range(epochs):
            anchors = self.sample_episode_anchors(
                length=length,
                episode=0,
                epoch=epoch,
                seed=42,
                stride=stride,
                max_anchors=max_anchors,
                window_mode="full_episode",
            )
            self.assertGreaterEqual(anchors[0], 0)
            self.assertLess(anchors[-1], length)
            self.assertTrue(np.all(np.diff(anchors) == stride))
            counts[anchors] += 1

        expected = epochs / stride
        self.assertGreater(counts[-1], expected * 0.8)
        self.assertGreater(counts[0], expected * 0.8)
        self.assertLess(abs(counts[-1] - counts[length // 2]) / expected, 0.2)
        self.assertTrue(np.all(counts > expected * 0.75))

    def test_balanced_window_eliminates_triangular_tail_dropoff_when_truncated(self):
        length, stride, max_anchors = 1600, 8, 64
        counts = np.zeros(length, dtype=np.int64)
        epochs = 8000
        for epoch in range(epochs):
            anchors = self.sample_episode_anchors(
                length=length,
                episode=3,
                epoch=epoch,
                seed=7,
                stride=stride,
                max_anchors=max_anchors,
                window_mode="balanced_window",
            )
            self.assertLessEqual(len(anchors), max_anchors)
            self.assertGreaterEqual(len(anchors), 1)
            if len(anchors) > 1:
                self.assertTrue(np.all(np.diff(anchors) == stride))
            counts[anchors] += 1

        head_mean = counts[:32].mean()
        mid_mean = counts[length // 2 - 16 : length // 2 + 16].mean()
        tail_mean = counts[-32:].mean()
        self.assertAlmostEqual(tail_mean / mid_mean, 1.0, delta=0.15)
        self.assertAlmostEqual(head_mean / mid_mean, 1.0, delta=0.15)
        self.assertGreater(counts[-1], mid_mean * 0.7)

    def test_rejects_removed_legacy_mode(self):
        with self.assertRaises(ValueError):
            self.sample_episode_anchors(
                length=1200,
                episode=0,
                epoch=0,
                seed=42,
                stride=16,
                max_anchors=32,
                window_mode="legacy_uniform_start",
            )


@unittest.skipIf(torch is None, "PyTorch is not installed in this environment")
class TestRoboTTTModules(unittest.TestCase):
    def test_compact_positions_avoid_padded_rope_gaps(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import token_positions

        pos = torch.tensor([5], dtype=torch.long)
        valid = torch.tensor([[True]], dtype=torch.bool)
        compact = token_positions(pos, valid, slots=33, mode="flattened")
        padded = token_positions(pos, valid, slots=57, mode="flattened")[..., :33]
        self.assertEqual(int(compact[0, 0, 0]), 5 * 33)
        self.assertEqual(int(compact[0, 0, -1]), 5 * 33 + 32)
        self.assertEqual(int(padded[0, 0, 0]), 5 * 57)

    def test_pre_norm_and_elastic_decay_forward_backward(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
            FastWeightTTT,
            TTTConfig,
        )

        cfg = TTTConfig(
            hidden_size=32,
            num_heads=4,
            mlp_ratio=2,
            tokens_per_anchor=12,
            use_pre_norm=True,
            compact_active_positions=True,
            fast_weight_decay=0.01,
            compile_inner=False,
        )
        module = FastWeightTTT(cfg)
        self.assertIsNotNone(module.pre_norm)

        x = torch.randn(2, 3, 12, 32, dtype=torch.float32, requires_grad=True)
        position = torch.zeros(2, dtype=torch.long)
        valid = torch.tensor([[True, True, False], [True, True, True]])
        out, state, rms = module(x, None, position, valid, active_tokens=8)

        self.assertEqual(tuple(out.shape), (2, 3, 12, 32))
        self.assertTrue(torch.equal(out[:, :, 8:], torch.zeros_like(out[:, :, 8:])))
        self.assertTrue(torch.equal(out[0, 2], torch.zeros_like(out[0, 2])))
        self.assertTrue(torch.isfinite(rms))
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_elastic_decay_pulls_state_toward_w0_on_zero_gradient(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
            FastWeightTTT,
            TTTConfig,
        )

        cfg = TTTConfig(
            hidden_size=16,
            num_heads=2,
            mlp_ratio=2,
            tokens_per_anchor=6,
            base_lr=1e-9,
            fast_weight_decay=0.1,
        )
        module = FastWeightTTT(cfg)
        w0 = module.initial_state(1)
        perturbed = type(w0)(*(t + 1.0 for t in w0))
        x = torch.zeros(1, 1, 6, 16)
        _, updated, _ = module(
            x,
            perturbed,
            torch.zeros(1, dtype=torch.long),
            torch.ones(1, 1, dtype=torch.bool),
            active_tokens=4,
        )
        dist_before = sum((a - b).square().sum() for a, b in zip(perturbed, w0))
        dist_after = sum((a - b).square().sum() for a, b in zip(updated, w0))
        self.assertLess(float(dist_after), float(dist_before))

    def test_resolve_active_tokens_accepts_terminal_masked_anchors(self):
        from types import SimpleNamespace

        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt_dit import (
            _resolve_active_tokens,
        )

        model = SimpleNamespace(_padding_aware_ttt=True, _memory_action_horizon=16)
        head = SimpleNamespace(_ttt_register_count=16)
        action_mask = torch.zeros(2, 40, 132)
        action_mask[0, :16, :12] = 1
        action_mask[1, :5, :12] = 1
        valid = torch.ones(1, 2, dtype=torch.bool)
        self.assertEqual(
            _resolve_active_tokens(model, head, action_mask, valid, valid), 33
        )

        bad_mask = action_mask.clone()
        bad_mask[0, 16, 0] = 1
        with self.assertRaises(ValueError):
            _resolve_active_tokens(model, head, bad_mask, valid, valid)

    def test_robocasa365_io_converters(self):
        from rlinf.models.embodiment.gr00t.simulation_io import (
            ACTION_CONVERSION_N1D7,
            OBS_CONVERSION,
        )

        env_obs = {
            "main_images": torch.zeros((2, 256, 256, 3), dtype=torch.uint8),
            "extra_view_images": torch.zeros((2, 1, 256, 256, 3), dtype=torch.uint8),
            "wrist_images": torch.zeros((2, 256, 256, 3), dtype=torch.uint8),
            "states": torch.zeros((2, 16), dtype=torch.float32),
            "task_descriptions": ["task a", "task b"],
        }
        converted = OBS_CONVERSION["robocasa365"](env_obs)
        self.assertEqual(
            converted["video.robot0_agentview_left"].shape, (2, 1, 256, 256, 3)
        )
        self.assertEqual(
            converted["video.robot0_agentview_right"].shape, (2, 1, 256, 256, 3)
        )
        self.assertEqual(converted["state.gripper_qpos"].shape, (2, 1, 2))

        decoded = {
            "end_effector_position": np.zeros((2, 16, 3), dtype=np.float32),
            "end_effector_rotation": np.zeros((2, 16, 3), dtype=np.float32),
            "gripper_close": np.array([[[-0.5]] * 16, [[0.5]] * 16], dtype=np.float32),
            "base_motion": np.zeros((2, 16, 4), dtype=np.float32),
            "control_mode": np.array([[[-0.1]] * 16, [[0.1]] * 16], dtype=np.float32),
        }
        actions = ACTION_CONVERSION_N1D7["robocasa365"](decoded, chunk_size=8)
        self.assertEqual(actions.shape, (2, 8, 12))
        self.assertTrue(np.all(actions[0, :, 6] == -1.0))
        self.assertTrue(np.all(actions[1, :, 6] == 1.0))


if __name__ == "__main__":
    unittest.main()
