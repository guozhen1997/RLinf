RoboTTT 监督微调
================

在 RoboCasa365 BowlAndCup 数据集上，用 `RoboTTT <https://research.nvidia.com/labs/gear/robottt/>`__\ （`arXiv:2607.15275 <https://arxiv.org/abs/2607.15275>`__）快权重测试时训练序列 SFT 微调 GR00T-N1.7，或运行同数据集上的单步 GR00T-N1.7 SFT 基线。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      GR00T-N1.7-3B · Cosmos-Reason2-2B

   .. grid-item-card:: 方法
      :text-align: center

      FSDP RoboTTT 序列 SFT · 单步 SFT

   .. grid-item-card:: 数据
      :text-align: center

      RoboCasa365 BowlAndCup（LeRobot）

   .. grid-item-card:: 硬件
      :text-align: center

      1–2 节点 · 8–16 张 A800 80 GB GPU

| **你将完成：** 安装 GR00T-N1.7 依赖 → 下载基座权重与数据集 → 启动 ``run_vla_sft.sh`` → 监控训练曲线与 checkpoint。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · ``nvidia/GR00T-N1.7-3B`` · ``nvidia/Cosmos-Reason2-2B`` · RoboCasa365 BowlAndCup LeRobot 数据集。

任务
~~~~

本页提供两套使用相同数据与动作空间的配置，方便直接对比 RoboTTT 序列微调与单步基线。

.. list-table::
   :header-rows: 1
   :widths: 38 30 32

   * - 配置文件（``examples/sft/config/``）
     - 训练模式
     - 说明
   * - ``robocasa365_bowlandcup_robottt_sft.yaml``
     - RoboTTT 序列 SFT
     - 整条 episode 序列 TBPTT，配 FP32 快权重记忆与因果写入窗口。
   * - ``robocasa365_bowlandcup_sft_gr00t_n1d7.yaml``
     - 单步 SFT
     - 流式单步 GR00T-N1.7 SFT 基线。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 字段
     - 规格
   * - 观测
     - 三视角 RGB 图像（``robot0_agentview_left``、``robot0_agentview_right``、``robot0_eye_in_hand``）与 16 维 PandaOmron 本体状态。
   * - 动作
     - 12 维 PandaOmron 动作，单次预测 16 步（20 Hz 下 0.8 s），闭环执行前 8 步（0.4 s，2.5 Hz）。
   * - 监督信号
     - Flow-Matching 均方误差，对超出 episode 末尾的填充动作做掩码屏蔽。
   * - 提示词
     - 来自 ``annotation.human.task_description`` 的自然语言任务指令。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: RoboTTT 序列 SFT

      **1. 安装环境**

      克隆 RLinf 并安装 GR00T-N1.7 与 RoboCasa365 所需依赖：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model gr00t_n1d7 --env robocasa365 && source .venv/bin/activate

      **2. 下载模型与数据**

      下载 GR00T-N1.7-3B 权重和本地 Cosmos-Reason2-2B 主干快照，并将 RoboCasa365 BowlAndCup LeRobot 数据集放到 ``./robocasa365_bowlandcup_lerobot``：

      .. code-block:: bash

         hf download nvidia/GR00T-N1.7-3B --local-dir ./GR00T-N1.7-3B
         hf download nvidia/Cosmos-Reason2-2B --local-dir ./Cosmos-Reason2-2B

      **3. 启动训练**

      ``examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml`` 默认面向 **2 节点（16 张 80 GB GPU）**\ （``cluster.num_nodes: 2``、``actor.global_batch_size: 32``）。多机训练请先按 :doc:`多节点训练 <../../guides/multi_node>` 组建 2 节点 Ray 集群，再在头节点传入本地路径启动：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robocasa365_bowlandcup_robottt_sft \
           actor.model.model_path=./GR00T-N1.7-3B \
           actor.model.backbone_model_path=./Cosmos-Reason2-2B \
           data.train_data_paths=./robocasa365_bowlandcup_lerobot

      若在单机 8 卡上运行，先在 ``examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml`` 中填好本地权重与数据路径，再覆盖节点数、卡号与全局批大小：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robocasa365_bowlandcup_robottt_sft \
           cluster.num_nodes=1 \
           cluster.component_placement.actor=0-7 \
           actor.global_batch_size=16

      训练每隔 ``runner.save_interval`` 步（默认 250 步）保存一次 checkpoint 至 ``checkpoints/global_step_<N>/``，包含完整权重、处理器文件、数据加载器进度与 RNG 状态。断点续训时传入 ``runner.resume_dir=./logs/<run>/checkpoints/global_step_250`` 即可从任意断点恢复。

   .. tab-item:: GR00T-N1.7 单步基线

      **1. 安装环境**

      复用 **RoboTTT 序列 SFT** 标签页中的 ``gr00t_n1d7`` 与 ``robocasa365`` 安装步骤。

      **2. 下载模型与数据**

      复用 **RoboTTT 序列 SFT** 标签页中准备好的 ``./GR00T-N1.7-3B``、``./Cosmos-Reason2-2B`` 与 ``./robocasa365_bowlandcup_lerobot`` 目录。

      **3. 启动训练**

      ``examples/sft/config/robocasa365_bowlandcup_sft_gr00t_n1d7.yaml`` 默认面向 **1 节点（8 张 GPU）** 且 ``actor.global_batch_size: 32``，在仓库根目录运行：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robocasa365_bowlandcup_sft_gr00t_n1d7 \
           actor.model.model_path=./GR00T-N1.7-3B \
           actor.model.backbone_model_path=./Cosmos-Reason2-2B \
           "data.train_data_paths=[./robocasa365_bowlandcup_lerobot]"

.. dropdown:: 关键配置

   RoboTTT 配方在对齐闭环部署的同时针对 80 GB 多机 FSDP 做了吞吐优化，常用配置项如下：

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - 配置项
        - 说明
      * - ``data.robottt.window_mode`` / ``stride`` / ``max_anchors``
        - 使用 ``full_episode`` 全轨迹采样，``stride: 8`` 对齐闭环 8 步执行步频，``max_anchors: 200``\ （1600 帧）完整覆盖 BowlAndCup 全部 episode。
      * - ``data.robottt.terminal_action_pad_mode``
        - 设为 ``mask``，末端观测可监督到最后一帧，超出 episode 末尾的动作填充位不计入误差。
      * - ``data.robottt.length_bucketed``
        - 每步按长度分桶采样并在整个 epoch 内保持均匀全量覆盖，减少跨卡 padding 浪费。
      * - ``actor.model.memory_action_horizon`` / ``memory_write_action_horizon``
        - 动作头在 16 步预测上读取记忆，快权重写入与块因果自注意力仅使用已执行的前 8 步，避免 ``stride: 8`` 重叠窗口下的未来动作标签泄漏。
      * - ``actor.model.clean_write_probability``
        - 跨卡同步的分层有界干净写入概率（默认 ``0.2``），让快权重接触无噪动作的同时防止显存尖峰。
      * - ``actor.model.tbptt_segment_length`` / ``gradient_checkpointing``
        - TBPTT 分段长度 8（64 帧），80 GB 显存下关闭 ``gradient_checkpointing`` 并开启 ``tf32_matmul_precision: high`` 提升吞吐。
      * - ``actor.fsdp_config.sharding_strategy``
        - ``hybrid_shard_zero2`` 在节点内 8 卡 NVLink 切分梯度与优化器状态，跨机 InfiniBand 每步仅同步一次；``fsdp_wrap_dit_blocks: false`` 降低逐 anchor 的 FSDP 调度开销。
      * - ``runner.max_steps`` / ``save_interval``
        - 共训练 3000 步（``global_batch_size: 32`` 下约 96,000 次 episode 遍历），每 250 步保存一次权重。

可视化与结果
------------

运行 ``tensorboard --logdir ./logs`` 查看训练曲线，指标定义见 :doc:`训练指标 <../../reference/metrics>`。

下表为在 2 节点 16 张 NVIDIA A800 80 GB GPU（InfiniBand 互联）上复现 RoboCasa365 BowlAndCup（104 条 episode，最长 1564 帧）的实测吞吐与显存：

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - 配置
     - 全局批大小
     - 单步耗时
     - 峰值显存
   * - RoboTTT ``hybrid_shard_zero2`` + 因果写入（``memory_write_action_horizon=8``）
     - 32 条完整 episode（2/GPU）
     - 约 58 s（不同长度桶 45–72 s）
     - 约 69.0 GB / 80 GB

训练至第 260 步时，``train/loss`` 从初始 1.28 平滑降至约 0.095，``train/ttt_state_rms`` 稳定在 0.0215–0.0220 区间。

.. dropdown:: 常见问题

   .. list-table::
      :header-rows: 1
      :widths: 40 60

      * - 现象
        - 处理
      * - 小于 80 GB 显存的 GPU 出现 OOM
        - 将 ``actor.micro_batch_size`` 降为 ``1``\ （并同步调整 ``actor.global_batch_size``），或开启 ``actor.model.gradient_checkpointing=true``。
      * - 多节点启动时 Ray 或 NCCL 卡住
        - 为 Ray 与 NCCL 显式绑定互通网卡（``--node-ip-address``、``NCCL_SOCKET_IFNAME``、``GLOO_SOCKET_IFNAME``），并将 ``NCCL_IB_HCA`` 指向活跃的 GPU InfiniBand 网卡。
      * - 离线集群加载主干或处理器失败
        - 设置 ``HF_HUB_OFFLINE=1`` 与 ``TRANSFORMERS_OFFLINE=1``，同时将 ``actor.model.model_path`` 和 ``actor.model.backbone_model_path`` 指向本地目录。
      * - 从中断处恢复训练
        - 将 ``runner.resume_dir`` 指向已保存的 ``checkpoints/global_step_<N>`` 目录，权重、优化器、学习率调度器、数据进度与 RNG 状态会自动恢复。
