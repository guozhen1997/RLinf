RoboTTT SFT
===========

Train GR00T-N1.7 with `RoboTTT <https://research.nvidia.com/labs/gear/robottt/>`__ (`arXiv:2607.15275 <https://arxiv.org/abs/2607.15275>`__) fast-weight test-time training sequence SFT, or run the single-step GR00T-N1.7 SFT baseline, on RoboCasa365 BowlAndCup.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      GR00T-N1.7-3B · Cosmos-Reason2-2B

   .. grid-item-card:: Methods
      :text-align: center

      FSDP RoboTTT Sequence SFT · Single-Step SFT

   .. grid-item-card:: Data
      :text-align: center

      RoboCasa365 BowlAndCup (LeRobot)

   .. grid-item-card:: Hardware
      :text-align: center

      1–2 nodes · 8–16× A800 80 GB GPU

| **You'll do:** install GR00T-N1.7 dependencies → download base weights and dataset → launch ``run_vla_sft.sh`` → monitor training curves and checkpoints.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · ``nvidia/GR00T-N1.7-3B`` · ``nvidia/Cosmos-Reason2-2B`` · RoboCasa365 BowlAndCup LeRobot dataset.

Tasks
~~~~~

Choose between full-episode RoboTTT sequence SFT and the single-step GR00T-N1.7 SFT baseline on the same dataset and action schema.

.. list-table::
   :header-rows: 1
   :widths: 38 30 32

   * - Config (``examples/sft/config/``)
     - Mode
     - Focus
   * - ``robocasa365_bowlandcup_robottt_sft.yaml``
     - RoboTTT sequence SFT
     - Full-episode TBPTT with FP32 fast-weight memory and causal write window.
   * - ``robocasa365_bowlandcup_sft_gr00t_n1d7.yaml``
     - Single-step SFT
     - Standard streaming single-step GR00T-N1.7 SFT baseline.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Field
     - Specification
   * - Observation
     - Three RGB views (``robot0_agentview_left``, ``robot0_agentview_right``, ``robot0_eye_in_hand``) and 16-dim PandaOmron proprioceptive state.
   * - Action
     - 12-dim PandaOmron action predicted over a 16-step horizon (0.8 s at 20 Hz) and executed in 8-step closed-loop chunks (0.4 s, 2.5 Hz).
   * - Reward
     - Supervised flow-matching MSE loss with terminal action padding masked out.
   * - Prompt
     - Natural-language task instruction from ``annotation.human.task_description``.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: RoboTTT Sequence SFT

      **1. Install**

      Clone RLinf and install the GR00T-N1.7 and RoboCasa365 environment:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model gr00t_n1d7 --env robocasa365 && source .venv/bin/activate

      **2. Download**

      Download the GR00T-N1.7-3B checkpoint and the local Cosmos-Reason2-2B backbone snapshot, and place the RoboCasa365 BowlAndCup LeRobot dataset under ``./robocasa365_bowlandcup_lerobot``:

      .. code-block:: bash

         hf download nvidia/GR00T-N1.7-3B --local-dir ./GR00T-N1.7-3B
         hf download nvidia/Cosmos-Reason2-2B --local-dir ./Cosmos-Reason2-2B

      **3. Launch**

      ``examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml`` defaults to **2 nodes (16× 80 GB GPUs)** with ``cluster.num_nodes: 2`` and ``actor.global_batch_size: 32``. For a 2-node run, start a 2-node Ray cluster following :doc:`Multi-Node Training <../../guides/multi_node>`, then launch from the head node with your local paths:

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robocasa365_bowlandcup_robottt_sft \
           actor.model.model_path=./GR00T-N1.7-3B \
           actor.model.backbone_model_path=./Cosmos-Reason2-2B \
           data.train_data_paths=./robocasa365_bowlandcup_lerobot

      To run on a single 8-GPU node, set the local paths in ``examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml`` and override the node count, placement, and batch size:

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robocasa365_bowlandcup_robottt_sft \
           cluster.num_nodes=1 \
           cluster.component_placement.actor=0-7 \
           actor.global_batch_size=16

      Training saves checkpoints every ``runner.save_interval`` steps (default 250) under ``checkpoints/global_step_<N>/``, including full weights, processor files, dataloader state, and RNG state. Pass ``runner.resume_dir=./logs/<run>/checkpoints/global_step_250`` to resume from any checkpoint.

   .. tab-item:: GR00T-N1.7 Baseline

      **1. Install**

      Install the same ``gr00t_n1d7`` and ``robocasa365`` environment shown in the **RoboTTT Sequence SFT** tab.

      **2. Download**

      Use the same ``./GR00T-N1.7-3B``, ``./Cosmos-Reason2-2B``, and ``./robocasa365_bowlandcup_lerobot`` directories from the **RoboTTT Sequence SFT** tab.

      **3. Launch**

      ``examples/sft/config/robocasa365_bowlandcup_sft_gr00t_n1d7.yaml`` defaults to **1 node (8 GPUs)** with ``actor.global_batch_size: 32``. Launch the single-step SFT baseline from the repository root:

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robocasa365_bowlandcup_sft_gr00t_n1d7 \
           actor.model.model_path=./GR00T-N1.7-3B \
           actor.model.backbone_model_path=./Cosmos-Reason2-2B \
           "data.train_data_paths=[./robocasa365_bowlandcup_lerobot]"

.. dropdown:: Key configuration

   The RoboTTT recipe aligns training with closed-loop deployment while keeping multi-node FSDP fast on 80 GB GPUs:

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Field
        - Description
      * - ``data.robottt.window_mode`` / ``stride`` / ``max_anchors``
        - Full-episode sampling (``full_episode``) with ``stride: 8`` matching 8-step closed-loop execution and ``max_anchors: 200`` (1600 frames) covering every BowlAndCup episode end to end.
      * - ``data.robottt.terminal_action_pad_mode``
        - ``mask`` supervises observations up to the final episode frame while masking padded future actions beyond the episode end.
      * - ``data.robottt.length_bucketed``
        - Groups similarly sized episodes per global step while keeping uniform full-epoch coverage, cutting cross-rank padding overhead.
      * - ``actor.model.memory_action_horizon`` / ``memory_write_action_horizon``
        - Action head reads memory over all 16 predicted steps while fast-weight writes and block-causal self-attention use only the executed first 8 steps, preventing future action leakage across overlapping ``stride: 8`` anchors.
      * - ``actor.model.clean_write_probability``
        - Stratified bounded clean-write rate (default ``0.2``) synchronized across ranks so fast-weight updates see clean ground-truth actions without activation memory spikes.
      * - ``actor.model.tbptt_segment_length`` / ``gradient_checkpointing``
        - TBPTT segment length 8 (64 frames) with ``gradient_checkpointing: false`` and ``tf32_matmul_precision: high`` for higher throughput on 80 GB GPUs.
      * - ``actor.fsdp_config.sharding_strategy``
        - ``hybrid_shard_zero2`` shards gradients and optimizer states inside each 8-GPU NVLink node and synchronizes across nodes once per step over InfiniBand; ``fsdp_wrap_dit_blocks: false`` reduces per-anchor FSDP overhead.
      * - ``runner.max_steps`` / ``save_interval``
        - 3000 steps (96,000 episode passes at ``global_batch_size: 32``) with checkpoints every 250 steps.

Visualization and Results
-------------------------

Monitor training curves in TensorBoard (``tensorboard --logdir ./logs``); see :doc:`Training metrics <../../reference/metrics>` for metric definitions.

The table below summarizes verified training throughput and convergence on RoboCasa365 BowlAndCup (104 episodes, up to 1564 frames) with 2 nodes of 8× NVIDIA A800 80 GB GPUs connected via InfiniBand:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Configuration
     - Global Batch
     - Step Time
     - Peak GPU Memory
   * - RoboTTT ``hybrid_shard_zero2`` + causal write (``memory_write_action_horizon=8``)
     - 32 full episodes (2/GPU)
     - ~58 s (45–72 s across length buckets)
     - ~69.0 GB / 80 GB

Loss drops from 1.28 at step 1 to ~0.095 by step 260 while ``train/ttt_state_rms`` remains stable around 0.0215–0.0220.

.. dropdown:: Troubleshooting

   .. list-table::
      :header-rows: 1
      :widths: 40 60

      * - Symptom
        - Fix
      * - Out of memory on GPUs with less than 80 GB
        - Set ``actor.micro_batch_size=1`` (and adjust ``actor.global_batch_size`` accordingly) or set ``actor.model.gradient_checkpointing=true``.
      * - Multi-node Ray or NCCL hangs at startup
        - Bind Ray and NCCL to the reachable cluster interface (``--node-ip-address``, ``NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME``) and set ``NCCL_IB_HCA`` to active GPU InfiniBand devices.
      * - Offline cluster fails when loading backbone or processor
        - Set ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``, and pass local paths for both ``actor.model.model_path`` and ``actor.model.backbone_model_path``.
      * - Resuming from a checkpoint
        - Set ``runner.resume_dir`` to the saved ``checkpoints/global_step_<N>`` directory; model weights, optimizer, scheduler, dataloader cursor, and RNG states restore automatically.
