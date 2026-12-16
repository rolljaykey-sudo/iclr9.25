# ACL 投稿前补算与发布需求清单（HPC 执行指令）

> **⚠️ 重要执行声明（阅后即删）**
> 本文件仅用于向 HPC 环境（或 HPC 端执行代理）下达补算、代码补齐与数据上传指令。
> 请在完成以下任务、通过全部一致性校验并准备 `git commit` / 重新上传到 `rolljaykey-sudo/iclr9.25`（`onepass` 分支）之前，**务必删除本文件（`HPC_ACL_EXPERIMENT_REQUEST.md`）**，严禁将本需求文档提交至公开仓库。

---

## 0. 任务总览与优先级

本次需求分为 **P0（纯 CPU / 零重训，必须完成，预计 5–15 分钟）** 和 **P1（GPU 重训，可选加强项）**：

- **P0（必须完成并上传）**：直接读取 HPC 本地保留的 `outputs_acl_p0/` 与 `outputs_stage3_v3/` 逐样本预测文件，补齐论文定稿与 ARR 复现审计所需的 4 项零重训产出。
- **P1（可选，仅在当前有空闲 GPU 且需要进一步冲高主会把握时执行）**：若本次目标为“先快速上传 P0 敲定论文初稿主线”，请直接跳过 P1，只做完 P0 后删除本文件并推送。

### 统一实验与统计协议（所有 P0 任务必须严格对齐）

- **范围**：全部 6 组 `(backbone, dataset)`，与 `supplementary_experiments/decompose.py` 保持一致：
  `CASES = [('llama', 'mosi'), ('llama', 'sims'), ('qwen', 'mosi'), ('qwen', 'sims'), ('qwen', 'mosei'), ('qwen', 'simsv2')]`
- **部署种子**：`SEEDS = (1111, 2222, 3333)`
- **量纲还原**：`scale = 1 if ds.startswith('sims') else 3`（`.npz` 中归一化的预测与真值 `z` 均乘以 `scale` 回到原量纲：MOSI/MOSEI 为 `[-3, 3]`，CH-SIMS/v2 为 `[-1, 1]`）。
- **配对区间协议**：严格复用 `supplementary_experiments/decompose.py` 中的 `intervals(ids, quantities)`：
  1. 先对同一片段在 3 个部署种子上的逐样本损失或差值取算术平均；
  2. 按源视频前缀 `clip_id.partition('$_$')[0]` 分组；
  3. 使用固定随机种子 `np.random.default_rng(20261213)` 进行 **5,000 次**源视频整组有放回抽样（按抽中片段总数加权）；
  4. 取 `[0.025, 0.975]` 百分位数作为 95% CI。
- **读出口径**：主模型 `C` 统一使用 OOF 校准后的 `Static_Simplex`（即 `tab['full']`，**不要**在新增产出表中重复输出与 `Static_Simplex` 全同的 `R_C / R_U / R_CU` 冗余列）。

---

## P0-1（核心必做）：极性锁定反事实 $C_{\mathrm{locked}}$ 与文本校准对照（全 6 组 × 双文本参照）

### 目的
此前仅在 Qwen 的模型内部文本头（`internal_T`）上做过极性锁定测试（MOSEI 保留 96.7%，CH-SIMS 65.3%，v2 67.5%）。为了决定是否将其作为 ACL 正文核心贡献，必须在 **独立训练的纯文本基线 `T`** 与 **Llama-2-7B** 上完成完整复算，并排除单调文本重校准的替代解释。

### 输入来源（对齐 `decompose.py` 路径约定）
对每个 `(bb, ds)` 与 `split ∈ {'valid', 'test'}`：
- `v3` 目录：`outputs_acl_p0/reference/{ds}`（Qwen）或 `outputs_acl_p0/llama/v3/{ds}/assess/0`（Llama），读取 `valid.npz` / `test.npz` 中的 `ids`, `z`, `seeds`, `text`（即 `internal_T`）, `full`（即 `C`）。
- 独立 `text` 目录：`outputs_acl_p0/{bb}/text/{ds}/assess/0`，读取 `valid.npz` / `test.npz` 中的 `text`（即独立 `T`），断言 `ids`、`seeds`、`z` 与 `v3` 严格一致。

### 精确计算公式（对 `T_anchor ∈ {'T', 'internal_T'}` 分别独立运行，均在原量纲 `score * scale` 下计算）

1. **极性锁定反事实预测 $C_{\mathrm{locked}}$**：
   $$C_{\mathrm{locked}, i} = \operatorname{sign}(T_{\mathrm{anchor}, i}) \cdot |C_i|$$
   其中 $\operatorname{sign}(x) \in \{-1, 0, +1\}$（即 `np.sign`）。无需真值，无需重训。

2. **最优非负线性文本缩放 $\hat{y}_{\mathrm{lin}} = \alpha^* T_{\mathrm{anchor}}$**：
   对每个部署种子 $s$ 独立在 **`valid` 集**上精确最小化 MAE：
   $$\alpha^*_s = \arg\min_{\alpha \ge 0} \frac{1}{n_{\mathrm{val}}} \sum_{i=1}^{n_{\mathrm{val}}} |\alpha T_{\mathrm{anchor}, i} - y_i|$$
   使用闭式加权中位数求解：过滤 $T_{\mathrm{anchor}, i} = 0$，计算比率 $r_i = y_i / T_{\mathrm{anchor}, i}$ 与权重 $w_i = |T_{\mathrm{anchor}, i}|$，按 $r_i$ 排序取累积权重首次达到 $\frac{1}{2}\sum w_j$ 的点，再取 $\alpha^*_s = \max(0, r)$。
   - 测试集上计算 $\hat{y}_{\mathrm{lin}, i} = \alpha^*_s T_{\mathrm{anchor}, i}$。
   - **中文截断核查**：在 CH-SIMS 和 CH-SIMS v2 上同时记录**不截断**和**截断到 `[-1, 1]`** 的结果（`lin_unclipped` 与 `lin_clipped`），验证两者差异。

3. **保号非负单调校准 $\hat{y}_{\mathrm{iso}} = \operatorname{sign}(T_{\mathrm{anchor}}) \cdot g^*(|T_{\mathrm{anchor}}|)$（加严对照）**：
   对每个部署种子 $s$ 独立在 **`valid` 集**上拟合非负单调递增映射 $g^*: |T_{\mathrm{anchor}}| \mapsto |y|$（例如使用 `sklearn.isotonic.IsotonicRegression(y_min=0.0, y_max=scale, increasing=True, out_of_bounds='clip')`；若环境无 sklearn 则用纯 NumPy 实现 PAVA 保序回归，并在脚本/表头写明损失为 L2 或 L1），测试集输出 $\operatorname{sign}(T_{\mathrm{anchor}, i}) \cdot g^*(|T_{\mathrm{anchor}, i}|)$。用于排除任意全局非线性单调文本重标定。

### 必查恒等式与输出文件
- 逐样本、逐种子断言恒等式（`atol=1e-10`）：
  $$|T - y| - |C - y| = \big(|T - y| - |C_{\mathrm{locked}} - y|\big) + \big(|C_{\mathrm{locked}} - y| - |C - y|\big)$$
- 逐种子核对 `MAE(T)`、`MAE(internal_T)`、`MAE(C)` 与现有 `supplementary_experiments/metrics.csv` 一致（`atol=1e-10`）。
- 输出文件（存入 `supplementary_experiments/`）：
  1. `supplementary_experiments/eval_polarity_lock.py`（可复跑脚本）
  2. `supplementary_experiments/polarity_lock_metrics.csv`：列含 `backbone, ds, split, anchor_type (T|internal_T), clips, videos, model (anchor|C_locked|lin_scale|lin_scale_clipped|iso_scale|C), mean, sd, 1111, 2222, 3333, alpha_1111, alpha_2222, alpha_3333`
  3. `supplementary_experiments/polarity_lock_contrasts.csv`：列含 `backbone, ds, split, anchor_type, clips, videos, contrast, mean, lo, hi, 1111, 2222, 3333, retained_ratio`
     - `contrast` 必须包含以下 6 项（正值均表示右侧模型误差更低）：
       - `anchor-C`（总净收益）
       - `anchor-C_locked`（仅改强度的收益）
       - `C_locked-C`（允许改极性的额外收益）
       - `lin_scale-C_locked`（极性锁定超越最优线性缩放的收益）
       - `lin_scale_clipped-C_locked`（中文截断版核验）
       - `iso_scale-C_locked`（极性锁定超越保号单调校准的收益）

---

## P0-2（核心必做）：CH-SIMS v2 未重合 15 来源（190 片段）敏感性审计

### 目的
`splits.csv` 显示 CH-SIMS v2 测试集 142 个来源前缀中有 127 个出现在训练集，仅剩 **15 个完全未重合来源（共 190 片段）**。审稿人必然追问中文高收益是否依赖训练-测试来源重合。需要在完全不重训的前提下，单独报告这 15 个未重合来源上的表现。

### 计算要求
1. 使用与 `splits.csv` 完全一致的训练/测试来源前缀集合（`clip_id.partition('$_$')[0]`），验证 `unseen_sources` 精确为 **15 组来源、190 片段**，`seen_sources` 为 **127 组来源、844 片段**。
2. 对 `subset ∈ {'unseen_15', 'seen_127', 'all_142'}` 分别计算 Qwen2.5-7B 在 CH-SIMS v2 测试集上的：
   - 模型 MAE（3 种子均值及逐种子）：`T`, `internal_T`, `B`, `C`, `C_locked (from T)`, `C_locked (from internal_T)`, `lin_scale (from T)`
   - 配对差值与 5,000 次源视频 bootstrap 95% CI（固定种子 `20261213`）：
     - `T-C`（含 `ΔQ`, `ΔJ`, `mae_reduction`）
     - `B-C`（含 `ΔQ`, `ΔJ`, `mae_reduction`）
     - `T-C_locked` 与 `C_locked-C`
     - `internal_T-C_locked` 与 `C_locked-C`
3. 输出文件：
   - `supplementary_experiments/simsv2_unseen_sources.csv`（可在 `eval_polarity_lock.py` 或独立脚本 `supplementary_experiments/eval_unseen_sources.py` 中生成）。

---

## P0-3（核心必做）：全 6 组 Oracle 预测空间与实际利用率统一表（补齐 Llama）

### 目的
此前仅在 Qwen 的 4 个数据集上计算过 `Oracle_2_hard` / `Oracle_4_hard` 与预测空间利用率；需要统一补齐 Llama-2-7B（MOSI、CH-SIMS）并核对 Qwen 4 组，保证论文 Finding 3 覆盖全部 6 组 `(backbone, ds)`。

### 计算要求
对全部 6 组 `CASES` 的 `test`（及 `valid`）集，基于 `v3` 保存的四路校准头预测 `head_T, head_TA, head_TV, head_TAV`（还原至原量纲）：
- `Oracle_2_hard`: 逐样本、逐种子在 `{T, TAV}` 中选绝对误差最小者（当缺任一非文本模态时仅可用 `T`）；
- `Oracle_4_hard`: 逐样本、逐种子在当前样本实际可用模态对应的头子集中选绝对误差最小者；
- `extra_oracle_headroom = MAE(Oracle_2_hard) - MAE(Oracle_4_hard)`；
- `realized_gain_B_to_C = MAE(B) - MAE(C)`；
- `utilization_ratio = realized_gain_B_to_C / extra_oracle_headroom`（如实保留正负号，并在表内同时列 `positive_clip_rate` 或说明跨数据集差异，以及 `MAE(B) - MAE(C)` 的 95% CI）。
- 核对 Qwen 4 组的 `Oracle_2_hard`、`Oracle_4_hard` 与 `outputs_stage3_v3/test_summary.md` 完全一致。
- 输出文件：`supplementary_experiments/oracle_utilization.csv`。

---

## P0-4（复现与 ARR Checklist 必做）：补齐 `acl_p0/` 源码 + 匿名源视频聚合表

### 目的
当前公开仓库存在两处审稿可复现性缺口：
1. `supplementary_experiments/protocol.json` 登记了 `acl_p0/{loss.py, models.py, plan.py, train.py}` 的 SHA-256，但公开仓库未提交 `acl_p0/` 目录；
2. 公开仓库仅有汇总表，第三方无法脱离私密预测目录独立复算补充实验与新诊断的视频级配对 bootstrap 区间。

### 执行要求
1. **提交 `acl_p0/` 源码**：将 `acl_p0/loss.py`, `acl_p0/models.py`, `acl_p0/plan.py`, `acl_p0/train.py`（及 `__init__.py` / 必要入口）添加到仓库根目录 `acl_p0/` 下。
   - 先用 SHA-256 核对是否与 `supplementary_experiments/protocol.json` 完全一致；
   - 若因清理本地私密路径必须修改代码，请保留改动最小化，并在 `supplementary_experiments/README.md` 注明哪几行做了路径清理。
2. **生成匿名源视频聚合表 `supplementary_experiments/video_aggregates.csv`**：
   - 严禁包含原始文本、特征或明文视频 URL；仅按 `(backbone, ds, split, video_idx, source_seen_in_train, clips)` 聚合（`video_idx` 为排序后的匿名整型编号 `0..V-1`）；
   - 记录每个源视频内 3 种子平均后的逐视频**片段总和**（足以精确复算所有视频级配对 bootstrap 区间！）：
     - 各模型（`T, internal_T, B1, A, B, C, C_locked_T, C_locked_intT, lin_scale_T, lin_scale_intT`）的 `sum_Q, sum_J, sum_MAE`（单头模型 `Q=MAE, J=0`）。
   - 同时提供一个轻量级纯 NumPy/标准库离线验证脚本（或扩充 `supplementary_experiments/check_release.py`），验证用 `video_aggregates.csv` 离线重算的配对区间与 `comparisons.csv`、`mae_contrasts.csv`、`polarity_lock_contrasts.csv`、`simsv2_unseen_sources.csv` **逐位一致（`atol=1e-10`）**！

---

## P1（可选 GPU 补强项 — 若本次仅做 P0 快速上传则跳过）

仅当 HPC 当前有充裕 GPU 时间、且决定在写初稿前进一步冲高主会录用率时，按以下性价比顺序选做：

1. **P1-1（最高优先级，仅 CH-SIMS，8 次训练：5 OOF + 3 deploy）**：
   - 在 CH-SIMS（Qwen2.5-7B）上重训一版 **损失掩码严格对齐的 `B4_matched`**（保留 1 个干净 `T` 头 + 3 个全输入查询，按固定顺序映射到 `TA, TV, TAV` 监督槽，完全复用 `comor_v2/stage3_v3/training.py` 的有效样本掩码、损失分母和 SoftMin，固定折划分与种子 `1111/2222/3333`）。
   - 报告 `B4_matched` 分别与原 `B4`、主模型 `V3` 的配对 MAE 差及 95% CI（彻底洗清原 `B4` 在 10.1% 双模态缺失样本上的监督混杂）。
2. **P1-2（高优先级，仅 CH-SIMS，6 次 deploy 训练）**：
   - 在 CH-SIMS 上为 Llama-2-7B 的 `A`（pair）和 `V3`（full）各补跑 2–3 个预先固定的部署种子（如 `4444, 5555`），检验 `A→B` 的辅助监督增益是否系统性存在（排除仅由种子 `1111` 单次欠拟合驱动）。
3. **P1-3（中优先级，同骨干外部基线）**：
   - 若官方代码可用，在完全相同的预提取特征与划分下复现 **MGSI (Qwen2.5-7B)**（3 种子，验证集选模），补强同骨干外部基线对比。

---

## 交付检查清单（上传前逐项确认）

- [ ] **P0-1**：`eval_polarity_lock.py`、`polarity_lock_metrics.csv`、`polarity_lock_contrasts.csv` 已生成并通过恒等式及 `metrics.csv` 对齐断言。
- [ ] **P0-2**：`simsv2_unseen_sources.csv` 已生成，验证 `unseen_15` 恰为 15 来源 / 190 片段。
- [ ] **P0-3**：`oracle_utilization.csv` 已生成，覆盖全 6 组并核对 Qwen 4 组与 `test_summary.md` 一致。
- [ ] **P0-4**：`acl_p0/` 源码与 `video_aggregates.csv` 已生成，且离线复算校验（含原 `python3 -B supplementary_experiments/check_release.py`）全部 PASS。
- [ ] **更新说明**：在 `supplementary_experiments/README.md` 末尾补充本次新增文件清单与复算命令。
- [ ] **清理本文件**：执行 `rm HPC_ACL_EXPERIMENT_REQUEST.md`（或确保其未被 `git add`），确认 `git status` 干净后再 `git push` 至 `onepass` 分支。
