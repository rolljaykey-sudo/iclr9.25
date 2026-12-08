# CoMoR Stage 1.5

以下命令从 `CoMoR_v2/` 运行。模型训练、五折教师、路由的完整推理、最终 test 评估和 GPU 预检均在已分配的 GPU 上执行。锁定配方、合并教师缓存和汇总可在 CPU 上执行。

```bash
py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
```

## Step A 基座筛选

1. 在分配的 GPU 上运行 `"$py" -B scripts/preflight_stage15_gpu.py --dataset mosi` 或 `--dataset sims`。预检默认用 `lora_full + hl_gauss`，可用 `--mode` 和 `--head` 指定其他组合。预检独立保存梯度、LoRA-B 范数、掩码、首层方向、重载以及自然门控回填误差。
2. `"$py" -B scripts/stage15_stepA_worker.py --phase screen` 领取两个数据集的 12 个 pilot。每个数据集以 1111 运行 `frozen / lora_full / lora_top8` × `scalar / hl_gauss`。支持多个 worker 并行，也可传 `--dataset`、`--mode`、`--head` 缩小范围。
3. `"$py" -B scripts/stage15_stepA_worker.py --lock-recipe --dataset mosi` 从六个完整 pilot 中按未舍入的 **valid MAE** 锁定配方，另对 `sims` 执行。精确同分按固定模式、头的枚举顺序处理。锁记录所有候选的分数和胜出 checkpoint 的哈希、最佳 epoch。
4. `"$py" -B scripts/stage15_stepA_worker.py --phase confirm` 补齐同配方的 G* 三种子。用 `--phase text` 拟合三个配对的独立 T*。这两个入口都支持 `--dataset` 和 `--seed`。

各数据集的 `step_a/<dataset>/<mode>/<head>/{G,T}/seed_<seed>/` 保存轻量 checkpoint、history、完成记录和 valid 导出。G 的 `valid/g_reference.csv` 包含自然门、四个硬端点、原始与官方口径的效用。四角 oracle 只在 00/10/01/11 内取最小误差。原生缺失屏蔽其槽位；观测存在的槽位在四角始终可见。T* 使用无包装和 A/V 的文本序列。G 的 00 仍保留包装和可见 Null，两者分别报告。

## Step B 折外教师与路由

```bash
"$py" -B scripts/build_7b_oof_stage15.py --dataset mosi --worker
"$py" -B scripts/build_7b_oof_stage15.py --dataset mosi --merge-only
"$py" -B scripts/fit_router_stage15.py --dataset mosi --seed 1111
```

同样处理 SIMS，路由种子为 `1111/2222/3333`。五个 worker 可以并行，每个进程一次训练一折；也可指定 `--fold 0..4`。每一折仅用其训练视频拟合 A/V 标准化参数和 G 权重。训练轮数取锁定 pilot 的最佳 epoch，学习率按原配方的最大轮数退火，留出折仅用于推理。合并时检查折、视频、每条 ID、可用模态、checkpoint 与数据/代码指纹，然后发布 `outputs_stage15/cache/oof_7b_utility_<dataset>.pt`。缓存包含单位为 `|y−ŷ|/s` 的逐端点误差、Shapley 收益、MAD 温度、软目标和权重。训练主目标使用连续原始值；另存 SIMS 按官方范围截断的诊断口径。

每个学生种子复用对应的 G*。G_cal 用加权 BCE 的解析最优常数，P/C 均用 FP32 的 10→16→1 网络、模态偏置、100 次全批 AdamW 更新、学习率 0.001、零权重衰减。三者只用训练 OOF 特征和 7B OOF 效用。纯 BCE 路由优化循环内的 7B 前向次数为 0。该命令随后加载或复用该种子的冻结 G* 做完整推理。可选 `--joint-loss-weight 0.1` 在每次 P/C 更新中加入一个训练微批的任务损失，仍冻结 G* 并保留门控梯度。此对照独立写入 `joint_0.1/`，G_cal 保持解析校准。

`step_b/<dataset>/{G_cal,P,C}/seed_<seed>/<split>/` 给出 normal、train mean gate、G_cal 和 20 次 shuffle。打乱在整个 split 的相同模态可用性组内，以样本为单位一起交换 A/V 门值；CSV 保留 donor ID。报告含与同一种子 G* 的配对 MAE 差、按视频 bootstrap 的区间及 gate–utility Spearman。所有任务指标由连续分数计算。SIMS 的人工单模态标签只用于最终 test 的事后分层。

## Test 解锁与汇总

```bash
"$py" -B scripts/stage15_stepA_worker.py --dataset mosi --unlock-test --variant G
"$py" -B scripts/stage15_stepA_worker.py --dataset mosi --unlock-test --variant T
"$py" -B scripts/fit_router_stage15.py --dataset mosi --seed 1111 --unlock-test
"$py" -B scripts/aggregate_stage15.py
```

各数据集分别解锁。Step A 须先确认三个匹配 G*，Step B 还须集齐同一路由训练配置的 3 种子 × 3 路由 valid 记录。路由 test 命令按种子执行三次。已完成的 test 重复调用只核对现有记录。官方 pkl 将特征和标签序列化在同一文件中，筛选与确认阶段反序列化文件、校验样本 ID 和帧审计，只提取 train/valid 的总标签。

汇总写入 `outputs_stage15/stage15_summary.{json,md}`，加 `--joint-loss-weight` 可汇总指定联合损失对照。valid 决策沿用 Stage 1 的 F1、打乱和相关性阈值，另单列新的 G* 强度目标与 G_cal。MOSI/SIMS 的 valid 基座 MAE 目标为 0.49/0.34，test 的 0.54/0.33 只作最终报告参考。每种子的配对值和视频区间保存在 JSON。

## 队列与文件边界

`scripts/job_stage15_worker.slurm` 为单卡 3090 模板，使用 `PHASE=preflight|screen|confirm|text|teacher|router`。指定语料可传 `DATASET=mosi|sims`，router 还需要 `SEED`，可传 `JOINT_LOSS_WEIGHT`。例如 `PHASE=teacher,DATASET=mosi` 的多个 worker 可领取同一语料的不同折。test 解锁是独立命令。每个工作单元使用 GPFS 的 `O_CREAT | O_EXCL` 排他认领，完成记录在导出之后原子发布。进程被强杀会留下写有 host、PID、Slurm job ID 的认领文件；确认原进程已终止后才能释放对应单个认领。重新运行会验证已有完成项，或从已提交的选模 checkpoint 继续导出。

Stage 1 的 `outputs/cache/oof_cache_{mosi,sims}.pt` 作为只读输入使用。Stage 1.5 的 checkpoint、临时文件、缓存、日志与结果统一位于 `outputs_stage15/`。CPU 回归套件用 `CUDA_VISIBLE_DEVICES='' "$py" -B -m unittest discover -s tests -v` 运行。
