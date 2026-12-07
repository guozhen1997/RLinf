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
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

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

    def test_causal_write_tokens_zero_future_action_leakage(self):
        from gr00t.model.modules.dit import AlternateVLDiT

        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
            FastWeightTTT,
            TTTConfig,
        )
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt_dit import (
            TTTDiT,
            TTTTransformerBlock,
        )

        # 1) Direct FastWeightTTT check: lookahead tokens [write:active] get readouts
        #    but have strictly zero gradient into the updated FastState.
        cfg = TTTConfig(
            hidden_size=32,
            num_heads=4,
            mlp_ratio=2,
            tokens_per_anchor=12,
            use_pre_norm=True,
            compact_active_positions=True,
            compile_inner=False,
        )
        ttt = FastWeightTTT(cfg)
        x = torch.randn(2, 2, 12, 32, dtype=torch.float32, requires_grad=True)
        pos = torch.zeros(2, dtype=torch.long)
        valid = torch.ones(2, 2, dtype=torch.bool)
        out, state, _ = ttt(x, None, pos, valid, active_tokens=10, write_tokens=6)
        state_loss = sum(t.square().sum() for t in state)
        (grad_state,) = torch.autograd.grad(state_loss, x, retain_graph=True)
        self.assertGreater(float(grad_state[:, :, :6].abs().max()), 0.0)
        self.assertEqual(float(grad_state[:, :, 6:].abs().max()), 0.0)
        (grad_out,) = torch.autograd.grad(out[:, :, 6:10].square().sum(), x)
        self.assertGreater(float(grad_out[:, :, 6:10].abs().max()), 0.0)

        # 2) Multi-layer AlternateVLDiT check (cross-attn + self-attn + cross-attn +
        #    self-attn): block-causal self-attention prevents lookahead tokens from
        #    leaking into prefix tokens and into any layer's FastWeightTTT state.
        dit = AlternateVLDiT(
            num_attention_heads=4,
            attention_head_dim=8,
            output_dim=32,
            num_layers=4,
            dropout=0.0,
            cross_attention_dim=32,
            norm_type="ada_norm",
            interleave_self_attention=True,
            attend_text_every_n_blocks=1,
        )
        dit.__class__ = TTTDiT
        dit._ttt_enabled = True
        for block in dit.transformer_blocks:
            block.__class__ = TTTTransformerBlock
            block.ttt = FastWeightTTT(cfg)

        hidden = torch.randn(2, 12, 32, dtype=torch.float32, requires_grad=True)
        enc = torch.randn(2, 6, 32, dtype=torch.float32)
        t_step = torch.tensor([10, 20], dtype=torch.long)
        img_mask = torch.tensor([[True, True, True, False, False, False]] * 2)
        bb_mask = torch.ones(2, 6, dtype=torch.bool)
        anchor_valid = torch.ones(2, 1, dtype=torch.bool)
        pred, memory, _ = dit(
            hidden,
            enc,
            timestep=t_step,
            image_mask=img_mask,
            backbone_attention_mask=bb_mask,
            memory=None,
            anchor_valid=anchor_valid,
            active_tokens=10,
            write_tokens=6,
        )
        mem_loss = sum(
            tensor.square().sum() for layer in memory.layers for tensor in layer
        )
        (grad_mem,) = torch.autograd.grad(mem_loss, hidden, retain_graph=True)
        self.assertGreater(float(grad_mem[:, :6].abs().max()), 0.0)
        self.assertEqual(float(grad_mem[:, 6:].abs().max()), 0.0)
        (grad_pred,) = torch.autograd.grad(pred[:, 6:10].square().sum(), hidden)
        self.assertGreater(float(grad_pred[:, 6:10].abs().max()), 0.0)
        self.assertGreater(float(grad_pred[:, :6].abs().max()), 0.0)

    def test_system_optimizations_preserve_state_dict_and_numerics(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
            FastWeightTTT,
            TTTConfig,
            TTTMemory,
            memory_state_rms,
        )
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt_dit import (
            _memory_is_finite,
            sequence_loss,
        )

        cfg = TTTConfig(
            hidden_size=32,
            num_heads=4,
            mlp_ratio=2,
            tokens_per_anchor=12,
            use_pre_norm=True,
            compact_active_positions=True,
            compile_inner=False,
        )
        ttt = FastWeightTTT(cfg)
        keys_before = set(ttt.state_dict().keys())
        x = torch.randn(2, 2, 12, 32, dtype=torch.float32)
        pos = torch.zeros(2, dtype=torch.long)
        valid = torch.ones(2, 2, dtype=torch.bool)
        _, state, _ = ttt(x, None, pos, valid, active_tokens=10, write_tokens=6)
        # Non-persistent caches must never pollute checkpoint state_dict keys.
        self.assertEqual(set(ttt.state_dict().keys()), keys_before)

        mem = TTTMemory((state,), torch.tensor([2, 2], dtype=torch.long))
        ref_rms = (
            sum(float(t.detach().float().square().sum().item()) for t in state)
            / sum(t.numel() for t in state)
        ) ** 0.5
        self.assertAlmostEqual(memory_state_rms(mem), ref_rms, places=6)
        self.assertTrue(bool(_memory_is_finite(mem).item()))

        bad_state = type(state)(
            state.w1.clone(), state.b1.clone(), state.w2.clone(), state.b2.clone()
        )
        bad_state.w1[0, 0, 0, 0] = float("nan")
        bad_mem = TTTMemory((bad_state,), torch.tensor([2, 2], dtype=torch.long))
        self.assertFalse(bool(_memory_is_finite(bad_mem).item()))

        # Batched sequence_loss matches per-anchor summed sequence_loss.
        b, t = 2, 4
        action_loss = torch.rand(b * t, 16, 12)
        action_mask = torch.ones(b * t, 16, 12)
        anchor_valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
        supervision = anchor_valid.clone()
        denom = torch.tensor([3.5, 3.5])
        batched = sequence_loss(
            action_loss, action_mask, anchor_valid, supervision, denom, validate=False
        )
        per_anchor_sum = sum(
            sequence_loss(
                action_loss.reshape(b, t, 16, 12)[:, i],
                action_mask.reshape(b, t, 16, 12)[:, i],
                anchor_valid[:, i : i + 1],
                supervision[:, i : i + 1],
                denom,
                validate=True,
            )
            for i in range(t)
        )
        self.assertAlmostEqual(float(batched), float(per_anchor_sum), places=6)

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

    def test_cast_model_preserving_ttt_fp32_keeps_ttt_and_buffers_fp32(self):
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
            FastWeightTTT,
            TTTConfig,
        )
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt_dit import (
            cast_model_preserving_ttt_fp32,
        )

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(16, 16)
                self.register_buffer("inv_freq", torch.linspace(0.1, 1.0, 8))
                self.ttt = FastWeightTTT(
                    TTTConfig(
                        hidden_size=16,
                        num_heads=2,
                        mlp_ratio=2,
                        tokens_per_anchor=6,
                    )
                )

        model = DummyModel()
        cast_model_preserving_ttt_fp32(model, torch.bfloat16)
        self.assertEqual(model.proj.weight.dtype, torch.bfloat16)
        self.assertEqual(model.proj.bias.dtype, torch.bfloat16)
        self.assertEqual(model.inv_freq.dtype, torch.float32)
        self.assertTrue(
            all(p.dtype == torch.float32 for p in model.ttt.parameters())
        )

    def test_batch_sequence_forward_matches_per_anchor_forward_and_gradients(self):
        from gr00t.model.modules.dit import AlternateVLDiT
        from transformers.feature_extraction_utils import BatchFeature

        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
            FastWeightTTT,
            TTTConfig,
        )
        from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt_dit import (
            TTTDiT,
            TTTTransformerBlock,
            ttt_sequence_forward,
        )

        b, t = 2, 4
        horizon, action_dim, width, registers = 8, 6, 32, 2
        cfg = TTTConfig(
            hidden_size=width,
            num_heads=4,
            mlp_ratio=2,
            tokens_per_anchor=registers + 1 + horizon,
            use_pre_norm=False,
            compact_active_positions=False,
            compile_inner=False,
        )

        class DummyActionHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action_horizon = horizon
                self.action_dim = action_dim
                self.num_timestep_buckets = 100
                self.state_dropout_prob = 0.0
                self.config = SimpleNamespace(
                    state_history_length=1, add_pos_embed=False
                )
                self._ttt_register_count = registers
                self._mask_padded_action_dims = False
                self._valid_action_dim = action_dim
                self.ttt_registers = torch.nn.Parameter(
                    torch.randn(1, registers, width) * 0.02
                )
                self.state_proj = torch.nn.Linear(4, width)
                self.action_in = torch.nn.Linear(action_dim, width)
                self.action_out = torch.nn.Linear(width, action_dim)
                dit = AlternateVLDiT(
                    num_attention_heads=4,
                    attention_head_dim=8,
                    output_dim=width,
                    num_layers=2,
                    dropout=0.0,
                    cross_attention_dim=width,
                    norm_type="ada_norm",
                    interleave_self_attention=True,
                    attend_text_every_n_blocks=1,
                )
                dit.__class__ = TTTDiT
                dit._ttt_enabled = True
                for block in dit.transformer_blocks:
                    block.__class__ = TTTTransformerBlock
                    block.ttt = FastWeightTTT(cfg)
                self.model = dit

            def set_frozen_modules_to_eval_mode(self):
                return None

            def process_backbone_output(self, backbone_output):
                return backbone_output

            def state_encoder(self, state, embodiment_id):
                return self.state_proj(state)

            def action_encoder(self, actions, buckets, embodiment_id):
                return self.action_in(actions)

            def action_decoder(self, hidden, embodiment_id):
                return self.action_out(hidden)

            def sample_time(self, batch_size, device, dtype):
                return torch.full((batch_size,), 0.35, device=device, dtype=dtype)

        class DummyModel(torch.nn.Module):
            def __init__(self, batch_forward: bool):
                super().__init__()
                self.action_head = DummyActionHead()
                self._ttt_installed = True
                self._ttt_enabled = True
                self._backbone_frozen = False
                self._training_memory_source = "supervised_noisy"
                self._clean_write_probability = 0.0
                self._padding_aware_ttt = True
                self._memory_action_horizon = 4
                self._memory_write_action_horizon = 4
                self._batch_sequence_forward = batch_forward

            def prepare_input(self, data):
                return data["backbone_inputs"], data["action_inputs"]

            def backbone(self, backbone_inputs):
                return backbone_inputs

        torch.manual_seed(123)
        ref_model = DummyModel(batch_forward=False)
        batched_model = DummyModel(batch_forward=True)
        batched_model.load_state_dict(ref_model.state_dict())

        action_mask = torch.zeros(b * t, horizon, action_dim)
        action_mask[:, :4, :4] = 1.0
        data = {
            "backbone_inputs": {
                "backbone_features": torch.randn(b * t, 6, width),
                "image_mask": torch.tensor(
                    [[True, True, True, False, False, False]] * (b * t)
                ),
                "backbone_attention_mask": torch.ones(b * t, 6, dtype=torch.bool),
            },
            "action_inputs": BatchFeature(
                {
                    "state": torch.randn(b * t, 1, 4),
                    "action": torch.randn(b * t, horizon, action_dim),
                    "action_mask": action_mask,
                    "embodiment_id": torch.zeros(b * t, dtype=torch.long),
                }
            ),
            "anchor_valid": torch.tensor(
                [[True, True, True, False], [True, True, True, True]]
            ),
            "supervision": torch.tensor(
                [[True, True, True, False], [True, True, True, True]]
            ),
            "denominator": torch.tensor([3.0, 4.0]),
        }

        torch.manual_seed(999)
        ref_out = ttt_sequence_forward(ref_model, data, memory=None)
        ref_out["loss"].backward()

        torch.manual_seed(999)
        batched_out = ttt_sequence_forward(batched_model, data, memory=None)
        batched_out["loss"].backward()

        self.assertAlmostEqual(
            float(ref_out["loss"]), float(batched_out["loss"]), places=5
        )
        self.assertAlmostEqual(
            float(ref_out["ttt_update_rms"]),
            float(batched_out["ttt_update_rms"]),
            places=5,
        )
        self.assertTrue(
            torch.equal(ref_out["memory"].position, batched_out["memory"].position)
        )
        for ref_layer, batched_layer in zip(
            ref_out["memory"].layers, batched_out["memory"].layers, strict=True
        ):
            for ref_t, batched_t in zip(ref_layer, batched_layer, strict=True):
                self.assertTrue(
                    torch.allclose(ref_t, batched_t, atol=1e-5, rtol=1e-5)
                )
        for (name, ref_p), (_, batched_p) in zip(
            ref_model.named_parameters(), batched_model.named_parameters(), strict=True
        ):
            self.assertIsNotNone(ref_p.grad, f"Missing ref grad for {name}")
            self.assertIsNotNone(batched_p.grad, f"Missing batched grad for {name}")
            self.assertTrue(
                torch.allclose(ref_p.grad, batched_p.grad, atol=1e-4, rtol=1e-4),
                f"Gradient mismatch for {name}: max_diff={(ref_p.grad - batched_p.grad).abs().max()}",
            )

    def test_window_index_sampler_and_action_supervision(self):
        from rlinf.data.datasets.gr00t.sequence import (
            WindowIndex,
            WindowSampler,
            validate_action_supervision,
        )

        lengths = [600, 520, 700]
        span = (32 - 1) * 16 + 16  # 512
        index = WindowIndex(lengths, span)
        self.assertEqual(len(index), sum(n - span + 1 for n in lengths))
        self.assertEqual(index.locate(0), (0, 0))
        self.assertEqual(index.locate(600 - span), (0, 600 - span))
        self.assertEqual(index.locate(600 - span + 1), (1, 0))
        with self.assertRaises(ValueError):
            WindowIndex([500, 600], span)

        # Rank sharding covers every window in epoch 0 with zero duplicates.
        size, world_size = 17, 4
        samplers = [WindowSampler(size, seed=42, rank=r, world_size=world_size) for r in range(world_size)]
        iters = [iter(s) for s in samplers]
        epoch0 = []
        for _ in range(5):
            for it in iters:
                ep, flat = next(it)
                if ep == 0:
                    epoch0.append(flat)
        self.assertEqual(sorted(epoch0), list(range(size)))

        # Exact state_dict / load_state_dict resume.
        s_a = WindowSampler(size, seed=7, rank=1, world_size=4)
        it_a = iter(s_a)
        _ = [next(it_a) for _ in range(6)]
        saved = it_a.state_dict()
        expected_next = [next(it_a) for _ in range(5)]

        s_b = WindowSampler(size, seed=7, rank=1, world_size=4)
        it_b = iter(s_b)
        it_b.load_state_dict(saved)
        self.assertEqual([next(it_b) for _ in range(5)], expected_next)

        # validate_action_supervision checks exact horizon prefix.
        good_mask = torch.zeros(40, 132)
        good_mask[:16, :12] = 1
        validate_action_supervision(
            {"action": torch.zeros(40, 132), "action_mask": good_mask}, 16
        )
        bad_tail = good_mask.clone()
        bad_tail[16, 0] = 1
        with self.assertRaises(ValueError):
            validate_action_supervision(
                {"action": torch.zeros(40, 132), "action_mask": bad_tail}, 16
            )

    def test_action_clipping_processor_and_policy_roundtrip(self):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.state_action.state_action_processor import StateActionProcessor
        from gr00t.data.types import ModalityConfig

        from rlinf.data.datasets.gr00t.action_processing import (
            ACTION_CLIP_KEY,
            ActionClippingProcessor,
            apply_action_clipping_policy,
            read_action_clipping_policy,
            save_action_clipping_policy,
        )

        modality_configs = {
            "new_embodiment": {
                "state": ModalityConfig(delta_indices=[0], modality_keys=["s"]),
                "action": ModalityConfig(delta_indices=[0, 1], modality_keys=["a"]),
            }
        }
        stats = {
            "new_embodiment": {
                "state": {
                    "s": {
                        "mean": [0.0],
                        "std": [1.0],
                        "min": [-2.0],
                        "max": [2.0],
                        "q01": [-1.0],
                        "q99": [1.0],
                    }
                },
                "action": {
                    "a": {
                        "mean": [0.0],
                        "std": [1.0],
                        "min": [-2.0],
                        "max": [2.0],
                        "q01": [-1.0],
                        "q99": [1.0],
                    }
                },
            }
        }
        base = StateActionProcessor(
            modality_configs=modality_configs,
            statistics=stats,
            clip_outliers=True,
            use_percentiles=True,
        )
        wrapper = SimpleNamespace(state_action_processor=base)
        apply_action_clipping_policy(wrapper, action_clip_outliers=False)
        proc = wrapper.state_action_processor
        self.assertIsInstance(proc, ActionClippingProcessor)
        self.assertTrue(proc.clip_outliers)
        self.assertFalse(proc.action_clip_outliers)

        # State still clips to [-1, 1], whereas action preserves outlier values (e.g. 2.5).
        out_state = proc.apply_state(
            {"s": np.array([[2.5]], dtype=np.float32)},
            EmbodimentTag.NEW_EMBODIMENT.value,
        )
        self.assertAlmostEqual(float(out_state["s"][0, 0]), 1.0, places=5)

        raw_action = {"a": np.array([[2.5], [-2.5]], dtype=np.float32)}
        norm_action = proc.apply_action(raw_action, EmbodimentTag.NEW_EMBODIMENT.value)
        self.assertAlmostEqual(float(norm_action["a"][0, 0]), 2.5, places=5)
        self.assertAlmostEqual(float(norm_action["a"][1, 0]), -2.5, places=5)
        unnorm = proc.unapply_action(norm_action, EmbodimentTag.NEW_EMBODIMENT.value)
        self.assertAlmostEqual(float(unnorm["a"][0, 0]), 2.5, places=5)
        self.assertAlmostEqual(float(unnorm["a"][1, 0]), -2.5, places=5)

        # Persist top-level action_clip_outliers in processor_config.json without polluting processor_kwargs.
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "processor_config.json"
            cfg_path.write_text(json.dumps({"processor_kwargs": {"clip_outliers": True}}))
            save_action_clipping_policy(tmp, wrapper)
            self.assertIs(read_action_clipping_policy(tmp), False)
            saved = json.loads(cfg_path.read_text())
            self.assertIs(saved[ACTION_CLIP_KEY], False)
            self.assertNotIn(ACTION_CLIP_KEY, saved["processor_kwargs"])

    def test_robottt_configs_align_with_noclip_sequence_windows(self):
        from omegaconf import OmegaConf

        repo_root = Path(__file__).resolve().parents[2]
        sft_cfg = OmegaConf.load(
            repo_root / "examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml"
        )
        eval_cfg = OmegaConf.load(
            repo_root / "evaluations/robocasa365/robocasa365_bowlandcup_robottt_eval.yaml"
        )

        self.assertEqual(sft_cfg.data.robottt.window_mode, "sequence_windows")
        self.assertIs(sft_cfg.data.robottt.action_clip_outliers, False)
        self.assertEqual(sft_cfg.data.robottt.stride, 16)
        self.assertEqual(sft_cfg.data.robottt.max_anchors, 32)
        self.assertEqual(sft_cfg.data.robottt.action_horizon, 16)
        self.assertIs(sft_cfg.data.robottt.consistent_sequence_augmentation, False)
        self.assertEqual(sft_cfg.data.robottt.loss_normalization, "per_sequence")
        self.assertIs(sft_cfg.actor.deterministic_training, True)
        self.assertEqual(sft_cfg.actor.model.tbptt_segment_length, 4)
        self.assertIs(sft_cfg.actor.model.batch_sequence_forward, True)
        self.assertEqual(sft_cfg.actor.model.tf32_matmul_precision, "highest")
        self.assertEqual(sft_cfg.actor.model.num_action_chunks, 16)
        self.assertEqual(sft_cfg.actor.model.memory_action_horizon, 16)
        self.assertEqual(sft_cfg.actor.model.memory_write_action_horizon, 16)
        self.assertEqual(sft_cfg.actor.model.clean_write_probability, 0.0)
        self.assertIs(sft_cfg.actor.model.rl_head_config.ttt.use_pre_norm, False)
        self.assertIs(
            sft_cfg.actor.model.rl_head_config.ttt.compact_active_positions, False
        )
        self.assertEqual(sft_cfg.runner.max_steps, 20000)
        self.assertEqual(sft_cfg.actor.optim.lr, 5.0e-05)

        self.assertEqual(eval_cfg.rollout.model.num_action_chunks, 16)
        self.assertEqual(eval_cfg.rollout.model.memory_action_horizon, 16)
        self.assertEqual(eval_cfg.rollout.model.memory_write_action_horizon, 16)
        self.assertEqual(eval_cfg.rollout.model.clean_write_probability, 0.0)
        self.assertIs(eval_cfg.rollout.model.rl_head_config.ttt.use_pre_norm, False)
        self.assertIs(
            eval_cfg.rollout.model.rl_head_config.ttt.compact_active_positions, False
        )


if __name__ == "__main__":
    unittest.main()
