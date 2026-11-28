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

"""Unit tests for the multi-simulator VLM SFT data collection toolkit."""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rlinf.models.embodiment.qwen_vlm.protocol import (
    LIBERO_SCHEMA,
    ROBODOJO_SCHEMA,
    parse_action,
    system_prompt,
)
from toolkits.sim_sft_data.adapters import (
    BaseSimDataAdapter,
    EpisodeContext,
    StepOutcome,
    Waypoint,
    get_sim_adapter,
    list_sim_adapters,
)
from toolkits.sim_sft_data.cot_synthesizer import (
    CoTSynthesisConfig,
    validate_cot_text,
)
from toolkits.sim_sft_data.keyframe import (
    KeyframeConfig,
    compute_relative_action,
    segment_keyframes,
    wrap_angle_rad,
)
from toolkits.sim_sft_data.perturbation import (
    PerturbationConfig,
    apply_perturbation,
    choose_perturbation_index,
)
from toolkits.sim_sft_data.pipeline import (
    ReplayConfig,
    collect_one_episode,
    load_collected_episodes,
    run_replay_collection,
)
from toolkits.sim_sft_data.schema import (
    CollectedEpisode,
    EpisodeSpec,
    MacroTurnRecord,
    SimSpec,
    build_system_prompt,
    episode_to_sft_sample,
    format_assistant_turn,
)


def _single_arm_state(
    x: float,
    y: float,
    z: float,
    yaw: float = 0.0,
    width: float = 8.0,
) -> dict[str, dict[str, float]]:
    return {
        "arm": {"x": x, "y": y, "z": z, "roll": 3.14, "pitch": 0.0, "yaw": yaw},
        "gripper": {"width": width},
    }


class _SyntheticPickPlaceAdapter(BaseSimDataAdapter):
    """In-memory kinematic simulator exercising Steps 1 & 2 end-to-end."""

    sim_spec = SimSpec(
        sim_name="synthetic_test",
        action_schema=LIBERO_SCHEMA,
        cameras=("agentview", "wrist"),
        environment_description="- agentview and wrist synthetic cameras.",
        default_camera_height=32,
        default_camera_width=32,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._state = _single_arm_state(40.0, 0.0, 25.0, width=8.0)
        self._holding = False
        self._goal_xy = (70.0, 20.0)
        self._obj_xy = (60.0, 10.0)

    @classmethod
    def list_episodes(
        cls,
        *,
        suite: str,
        task_ids: list[int] | None = None,
        max_trials_per_task: int = 2,
        demo_dir: Path | None = None,
        seed: int = 0,
    ) -> list[EpisodeSpec]:
        del demo_dir
        tids = [0] if task_ids is None else task_ids
        return [
            EpisodeSpec(
                sim_name="synthetic_test",
                suite=suite,
                task_id=tid,
                trial_id=tr,
                task_name=f"task_{tid}",
                seed=seed + tr,
            )
            for tid in tids
            for tr in range(max_trials_per_task)
        ]

    def _render(self) -> list[np.ndarray]:
        return [
            np.full((self.camera_height, self.camera_width, 3), 64, dtype=np.uint8),
            np.full((self.camera_height, self.camera_width, 3), 128, dtype=np.uint8),
        ]

    def open_episode(self, spec: EpisodeSpec) -> EpisodeContext:
        self._state = _single_arm_state(40.0, 0.0, 25.0, width=8.0)
        self._holding = False
        return EpisodeContext(
            spec=spec,
            instruction="pick up the black bowl and place it on the plate",
            source_type="privileged_planner",
            initial_state=copy.deepcopy(self._state),
            initial_images=self._render(),
        )

    def plan_waypoints(
        self, ctx: EpisodeContext, keyframe_cfg: KeyframeConfig
    ) -> list[Waypoint]:
        del ctx, keyframe_cfg
        ox, oy = self._obj_xy
        gx, gy = self._goal_xy
        return [
            Waypoint(_single_arm_state(ox, oy, 15.0, width=8.0), "approach_obj"),
            Waypoint(_single_arm_state(ox, oy, 2.0, width=8.0), "pre_grasp"),
            Waypoint(
                _single_arm_state(ox, oy, 2.0, width=0.0),
                "grasp",
                explicit_gripper_delta={"gripper": -8.0},
            ),
            Waypoint(_single_arm_state(ox, oy, 18.0, width=0.0), "lift"),
            Waypoint(_single_arm_state(gx, gy, 18.0, width=0.0), "transit"),
            Waypoint(_single_arm_state(gx, gy, 5.0, width=0.0), "pre_place"),
            Waypoint(
                _single_arm_state(gx, gy, 5.0, width=8.0),
                "release",
                explicit_gripper_delta={"gripper": 8.0},
            ),
        ]

    def execute_macro_action(self, action: dict[str, dict[str, float]]) -> StepOutcome:
        for axis, delta in action["arm"].items():
            self._state["arm"][axis] += float(delta)
        grip_delta = float(action["gripper"]["width"])
        if grip_delta < 0:
            self._state["gripper"]["width"] = 0.0
            ax, ay, az = (
                self._state["arm"]["x"],
                self._state["arm"]["y"],
                self._state["arm"]["z"],
            )
            if (
                math.hypot(ax - self._obj_xy[0], ay - self._obj_xy[1]) < 1.5
                and az <= 3.5
            ):
                self._holding = True
        elif grip_delta > 0:
            self._state["gripper"]["width"] = 8.0
            if self._holding:
                self._obj_xy = (self._state["arm"]["x"], self._state["arm"]["y"])
                self._holding = False

        if self._holding:
            self._obj_xy = (self._state["arm"]["x"], self._state["arm"]["y"])

        placed = (
            not self._holding
            and math.hypot(
                self._obj_xy[0] - self._goal_xy[0], self._obj_xy[1] - self._goal_xy[1]
            )
            < 1.5
        )
        return StepOutcome(
            state=copy.deepcopy(self._state),
            images=[] if placed else self._render(),
            reward=1.0 if placed else 0.0,
            done=placed,
            success=placed,
            outcome="done" if placed else "reached",
            native_steps=15,
        )

    def close(self) -> None:
        return None


def test_five_sim_adapters_registered_with_valid_specs() -> None:
    registered = set(list_sim_adapters())
    expected = {"libero", "maniskill", "robotwin", "robolab", "robodojo"}
    assert expected.issubset(registered)

    for sim_name in expected:
        cls = get_sim_adapter(sim_name)
        spec = cls.sim_spec
        assert spec.sim_name == sim_name
        assert len(spec.cameras) >= 2
        assert spec.environment_description.strip()
        assert spec.action_schema in (LIBERO_SCHEMA, ROBODOJO_SCHEMA)

    # LIBERO and RoboDojo prompts stay byte-identical to protocol.system_prompt.
    libero_spec = get_sim_adapter("libero").sim_spec
    assert build_system_prompt("pick the bowl", libero_spec) == system_prompt(
        "pick the bowl", LIBERO_SCHEMA
    )
    robodojo_spec = get_sim_adapter("robodojo").sim_spec
    assert build_system_prompt("fold the cloth", robodojo_spec) == system_prompt(
        "fold the cloth", ROBODOJO_SCHEMA
    )


def test_keyframe_segmentation_and_relative_action_wrap() -> None:
    # Dense trajectory: approach -> descend -> close gripper -> lift -> move -> open.
    dense = []
    for i in range(10):
        dense.append(_single_arm_state(40.0 + 2.0 * i, 0.0, 20.0, width=8.0))
    for i in range(6):
        dense.append(_single_arm_state(60.0, 0.0, 20.0 - 3.0 * i, width=8.0))
    dense.append(_single_arm_state(60.0, 0.0, 2.0, width=0.0))
    for i in range(6):
        dense.append(_single_arm_state(60.0, 0.0, 2.0 + 3.0 * i, width=0.0))
    for i in range(8):
        dense.append(_single_arm_state(60.0, 2.5 * i, 20.0, width=0.0))
    dense.append(_single_arm_state(60.0, 20.0, 20.0, width=8.0))

    kfs = segment_keyframes(dense, LIBERO_SCHEMA, KeyframeConfig())
    assert kfs == sorted(set(kfs))
    assert kfs[-1] == len(dense) - 1
    assert 4 <= len(kfs) <= 16

    # Angle wrap around +-pi stays shortest-arc.
    assert abs(wrap_angle_rad(math.pi * 1.9) - (-math.pi * 0.1)) < 1e-6
    curr = _single_arm_state(50.0, 10.0, 5.0, yaw=3.10, width=8.0)
    tgt = _single_arm_state(55.5, 10.0, 5.0, yaw=-3.10, width=7.6)
    rel = compute_relative_action(curr, tgt, LIBERO_SCHEMA)
    assert rel["arm"]["x"] == 5.5
    assert abs(rel["arm"]["yaw"] - 0.08) < 0.02
    # Small width jitter within deadband snaps to 0.0.
    assert rel["gripper"]["width"] == 0.0


def test_perturbation_modes_and_recovery_collection(tmp_path: Path) -> None:
    base_action = {
        "arm": {"x": 5.0, "y": -3.0, "z": -10.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 0.0},
    }
    cfg = PerturbationConfig(enabled=True, recovery_ratio=1.0)
    for mode in ("xy_miss", "z_short", "premature_close"):
        perturbed, event = apply_perturbation(
            base_action,
            LIBERO_SCHEMA,
            cfg,
            random.Random(7),
            phase_tag="pre_grasp",
            forced_mode=mode,
        )
        assert event.mode == mode
        assert perturbed != base_action
        if mode == "premature_close":
            assert perturbed["gripper"]["width"] == -8.0

    idx = choose_perturbation_index(
        ["approach_obj", "pre_grasp", "grasp", "lift", "pre_place"], random.Random(0)
    )
    assert idx in (0, 1, 4)

    # Full closed-loop Step 1 + Step 2 recovery on the synthetic simulator.
    adapter = _SyntheticPickPlaceAdapter()
    spec = EpisodeSpec(
        sim_name="synthetic_test",
        suite="demo",
        task_id=0,
        trial_id=0,
        task_name="pick_bowl",
    )
    replay_cfg = ReplayConfig(
        output_dir=tmp_path,
        perturbation_cfg=PerturbationConfig(enabled=True, recovery_ratio=1.0),
    )
    episode, status = collect_one_episode(adapter, spec, replay_cfg, random.Random(3))
    assert status == "ok"
    assert episode is not None
    assert episode.success is True
    assert episode.is_recovery_episode is True
    assert len(episode.perturbation_turns) == 1
    assert any(t.is_perturbed_turn for t in episode.turns)
    assert any(t.is_recovery_turn for t in episode.turns)
    for t in episode.turns:
        for rel_path in t.image_paths:
            assert (tmp_path / rel_path).is_file()


def test_cot_anti_leakage_filter_and_sft_roundtrip(tmp_path: Path) -> None:
    cfg = CoTSynthesisConfig()
    clean_cot = (
        "In the agentview frame, the black bowl sits slightly ahead and to the left of the gripper, "
        "while the wrist view shows the open fingers are 4 cm above the rim. The previous approach "
        "aligned the arm above the bowl without collision, so I should descend 10 cm along negative z "
        "while keeping the gripper open to prepare for grasping the rim."
    )
    ok, reason = validate_cot_text(clean_cot, cfg)
    assert ok, reason

    leaked_examples = [
        "Based on the ground truth action provided, I move -10 cm in z to grasp the bowl cleanly and complete the task step.",
        "The verified action says to shift +4 cm in x so I will follow that hint and close the gripper fingers immediately.",
        "<think>Moving down 10 cm toward the bowl rim based on camera observations in both views.</think>",
        '```json\n{"arm": {}}\n``` ' + clean_cot,
        "Too short.",
    ]
    for bad in leaked_examples:
        ok, _ = validate_cot_text(bad, cfg)
        assert not ok, f"Expected leakage/quality rejection for: {bad!r}"

    action = {
        "arm": {"x": 2.5, "y": -1.0, "z": -8.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 0.0},
    }
    rendered = format_assistant_turn(clean_cot, action, LIBERO_SCHEMA)
    assert parse_action(rendered, LIBERO_SCHEMA) == action

    ep = CollectedEpisode(
        episode_id="libero__libero_spatial__t000_tr000",
        sim_name="libero",
        suite="libero_spatial",
        task_id=0,
        trial_id=0,
        task_name="task_0",
        instruction="pick up the black bowl and place it on the plate",
        system_prompt=system_prompt(
            "pick up the black bowl and place it on the plate", LIBERO_SCHEMA
        ),
        action_schema={k: list(v) for k, v in LIBERO_SCHEMA.items()},
        cameras=["agentview", "wrist"],
        source_type="privileged_planner",
        success=True,
        total_native_steps=85,
        is_recovery_episode=False,
        perturbation_turns=[],
        turns=[
            MacroTurnRecord(
                turn_idx=0,
                state=_single_arm_state(45.0, 5.0, 18.0),
                next_state=_single_arm_state(47.5, 4.0, 10.0),
                action=action,
                image_paths=["images/ep/t0_agentview.png", "images/ep/t0_wrist.png"],
                cameras=["agentview", "wrist"],
                outcome="reached",
                native_steps=20,
                reward=1.0,
                done=True,
                cot_text=clean_cot,
                cot_char_count=len(clean_cot),
            )
        ],
    )
    sample = episode_to_sft_sample(ep)
    assert len(sample.messages) == 3
    assert sample.messages[0]["role"] == "system"
    assert sample.messages[1]["role"] == "user"
    assert sample.messages[2]["role"] == "assistant"
    assert parse_action(sample.messages[2]["content"], LIBERO_SCHEMA) == action
    assert sample.images == ["images/ep/t0_agentview.png", "images/ep/t0_wrist.png"]
    assert sample.metadata["turn_supervision_mask"] == [True]

    # Round-trip JSONL persistence via run_replay_collection helper.
    jsonl_path = tmp_path / "verified_episodes.jsonl"
    import json

    jsonl_path.write_text(json.dumps(ep.to_dict()) + "\n", encoding="utf-8")
    loaded = load_collected_episodes(jsonl_path)
    assert len(loaded) == 1
    assert loaded[0].episode_id == ep.episode_id
    assert loaded[0].turns[0].action == action
    assert callable(run_replay_collection)


def test_multitask_suite_enumeration_across_all_four_sibling_sims(
    tmp_path: Path,
) -> None:
    from toolkits.sim_sft_data.adapters import (
        ManiSkillSimDataAdapter,
        RoboDojoSimDataAdapter,
        RoboLabSimDataAdapter,
        RoboTwinSimDataAdapter,
        resolve_maniskill_tasks,
        resolve_robodojo_tasks,
        resolve_robolab_tasks,
        resolve_robotwin_tasks,
    )

    assert len(resolve_maniskill_tasks("maniskill_tabletop")) == 8
    ms_specs = ManiSkillSimDataAdapter.list_episodes(
        suite="maniskill_tabletop", max_trials_per_task=2
    )
    assert len(ms_specs) == 16
    assert {s.task_name for s in ms_specs} == set(
        resolve_maniskill_tasks("maniskill_tabletop")
    )

    assert len(resolve_robotwin_tasks("robotwin_all")) == 22
    rt_specs = RoboTwinSimDataAdapter.list_episodes(
        suite="robotwin_core", task_ids=[0, 1, 2], max_trials_per_task=2
    )
    assert len(rt_specs) == 6
    assert [s.task_name for s in rt_specs[:2]] == ["adjust_bottle", "adjust_bottle"]

    assert len(resolve_robolab_tasks("robolab_core")) == 8
    manifest = tmp_path / "robolab_tasks.json"
    manifest.write_text('{"tasks": ["BananaInBowlTask", "CubeInBowlTask"]}')
    assert resolve_robolab_tasks("custom", manifest_path=manifest) == [
        "BananaInBowlTask",
        "CubeInBowlTask",
    ]
    rl_specs = RoboLabSimDataAdapter.list_episodes(
        suite="robolab_core", task_ids=[0, 1], max_trials_per_task=2
    )
    assert len(rl_specs) == 4

    assert len(resolve_robodojo_tasks("robodojo_core")) == 10
    rd_specs = RoboDojoSimDataAdapter.list_episodes(
        suite="robodojo_core", task_ids=[0, 1, 2], max_trials_per_task=2
    )
    assert len(rd_specs) == 6
    assert rd_specs[0].task_name == "general_pickup"


def test_hdf5_keyframe_extraction_for_maniskill_robotwin_robolab_robodojo(
    tmp_path: Path,
) -> None:
    h5py = pytest.importorskip("h5py")
    from toolkits.sim_sft_data.adapters import (
        ManiSkillSimDataAdapter,
        RoboDojoSimDataAdapter,
        RoboLabSimDataAdapter,
        RoboTwinSimDataAdapter,
    )

    t_steps = 20
    xs = np.linspace(0.40, 0.65, t_steps)
    zs = np.concatenate([np.full(10, 0.20), np.linspace(0.20, 0.05, 10)])
    dummy_img = np.zeros((16, 16, 3), dtype=np.uint8)

    # 1. ManiSkill HDF5
    ms_h5 = tmp_path / "PickCube-v1_demo.h5"
    with h5py.File(ms_h5, "w") as hf:
        tcp = np.zeros((t_steps, 7), dtype=np.float64)
        tcp[:, 0] = xs
        tcp[:, 2] = zs
        tcp[:, 3] = 1.0  # identity quat w=1
        qpos = np.full((t_steps, 9), 0.04, dtype=np.float64)
        qpos[12:, -2:] = 0.0
        hf.create_dataset("traj_0/obs/extra/tcp_pose", data=tcp)
        hf.create_dataset("traj_0/obs/agent/qpos", data=qpos)
    ms_specs = ManiSkillSimDataAdapter.list_episodes(
        suite="PickCube-v1", max_trials_per_task=1, demo_dir=tmp_path
    )
    ms_ctx = EpisodeContext(
        spec=ms_specs[0],
        instruction="pick cube",
        source_type="hdf5_demo",
        initial_state=_single_arm_state(40.0, 0.0, 20.0),
        initial_images=[dummy_img, dummy_img],
    )
    ms_wps = ManiSkillSimDataAdapter().plan_waypoints(ms_ctx, KeyframeConfig())
    assert len(ms_wps) >= 2

    # 2. RoboTwin dual-arm HDF5 (7D quat poses)
    rt_h5 = tmp_path / "adjust_bottle_0.hdf5"
    with h5py.File(rt_h5, "w") as hf:
        lp = np.zeros((t_steps, 7), dtype=np.float64)
        rp = np.zeros((t_steps, 7), dtype=np.float64)
        lp[:, 0] = xs
        lp[:, 2] = zs
        lp[:, 3] = 1.0
        rp[:, 3] = 1.0
        lg = np.concatenate([np.ones(12), np.zeros(t_steps - 12)])
        rg = np.ones(t_steps)
        hf.create_dataset("endpose/left_endpose", data=lp)
        hf.create_dataset("endpose/right_endpose", data=rp)
        hf.create_dataset("endpose/left_gripper", data=lg)
        hf.create_dataset("endpose/right_gripper", data=rg)
    rt_specs = RoboTwinSimDataAdapter.list_episodes(
        suite="adjust_bottle", max_trials_per_task=1, demo_dir=tmp_path
    )
    dual_init = {
        "left_arm": {
            "x": 40.0,
            "y": 0.0,
            "z": 20.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "left_gripper": {"width": 8.0},
        "right_gripper": {"width": 8.0},
    }
    rt_ctx = EpisodeContext(
        spec=rt_specs[0],
        instruction="adjust bottle",
        source_type="hdf5_demo",
        initial_state=dual_init,
        initial_images=[dummy_img, dummy_img, dummy_img],
    )
    rt_wps = RoboTwinSimDataAdapter().plan_waypoints(rt_ctx, KeyframeConfig())
    assert len(rt_wps) >= 2
    assert set(rt_wps[0].target_state.keys()) == set(ROBODOJO_SCHEMA.keys())

    # 3. RoboLab DROID-format HDF5
    rl_h5 = tmp_path / "BananaInBowlTask_0.hdf5"
    with h5py.File(rl_h5, "w") as hf:
        cart = np.zeros((t_steps, 6), dtype=np.float64)
        cart[:, 0] = xs
        cart[:, 2] = zs
        grip = np.concatenate([np.ones(12), np.zeros(t_steps - 12)])
        hf.create_dataset("observation/robot_state/cartesian_position", data=cart)
        hf.create_dataset("observation/robot_state/gripper_position", data=grip)
    rl_specs = RoboLabSimDataAdapter.list_episodes(
        suite="BananaInBowlTask", max_trials_per_task=1, demo_dir=tmp_path
    )
    rl_ctx = EpisodeContext(
        spec=rl_specs[0],
        instruction="put banana in bowl",
        source_type="hdf5_demo",
        initial_state=_single_arm_state(40.0, 0.0, 20.0),
        initial_images=[dummy_img, dummy_img],
    )
    rl_wps = RoboLabSimDataAdapter().plan_waypoints(rl_ctx, KeyframeConfig())
    assert len(rl_wps) >= 2

    # 4. RoboDojo dual-arm HDF5 + dual-arm perturbation check
    rd_h5 = tmp_path / "put_bottles_into_dustbin_0.hdf5"
    with h5py.File(rd_h5, "w") as hf:
        lp = np.zeros((t_steps, 6), dtype=np.float64)
        rp = np.zeros((t_steps, 6), dtype=np.float64)
        lp[:, 0] = xs
        lp[:, 2] = zs
        lg = np.concatenate([np.full(12, 0.08), np.zeros(t_steps - 12)])
        rg = np.full(t_steps, 0.08)
        hf.create_dataset("left_eef_pose", data=lp)
        hf.create_dataset("right_eef_pose", data=rp)
        hf.create_dataset("left_gripper_width", data=lg)
        hf.create_dataset("right_gripper_width", data=rg)
    rd_specs = RoboDojoSimDataAdapter.list_episodes(
        suite="put_bottles_into_dustbin", max_trials_per_task=1, demo_dir=tmp_path
    )
    rd_ctx = EpisodeContext(
        spec=rd_specs[0],
        instruction="put bottles into dustbin",
        source_type="hdf5_demo",
        initial_state=dual_init,
        initial_images=[dummy_img, dummy_img, dummy_img],
    )
    rd_wps = RoboDojoSimDataAdapter().plan_waypoints(rd_ctx, KeyframeConfig())
    assert len(rd_wps) >= 2

    # Dual-arm Step 2 perturbation targets the active arm and its paired gripper.
    dual_action = compute_relative_action(
        dual_init, rd_wps[0].target_state, ROBODOJO_SCHEMA
    )
    perturbed, ev = apply_perturbation(
        dual_action,
        ROBODOJO_SCHEMA,
        PerturbationConfig(enabled=True, recovery_ratio=1.0),
        random.Random(1),
        forced_mode="premature_close",
    )
    assert ev.target_part == "left_arm"
    assert ev.gripper_part == "left_gripper"
    assert perturbed["left_gripper"]["width"] == -8.0
