# CoMoR Stage 1.6A

同一份训练 OOF 表拟合三个预测空间模型族。所有参数、特征中心和尺度在官方 train 上确定。验证按 MOSI、CH-SIMS 各三个部署种子配对，入口打印本次协议的 SHA256。产物位于 `outputs_stage16/<SHA256>/`。

## 运行入口

在项目根目录使用历史 Qwen 环境。CPU 回归入口把旧源码和两个轻量探针缓存复制到 Stage 1.6 的临时目录。旧测试写入的所有夹具随该目录销毁。完整日志在 `outputs_stage16/.runtime/unittest.log`。

```bash
py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
"$py" -B scripts/test_stage16.py
```

在已有 GPU 分配中，每个进程绑定一张卡，用下面的入口认领队列。批处理模板为 `scripts/job_stage16_worker.slurm`，可启动多个相同作业。默认消费两套数据集的完整验证图。用 `--dataset` 限定数据集时，跨数据集汇总由 `aggregate_stage16.py` 完成。

```bash
"$py" -B scripts/stage16_worker.py
```

分步执行可以使用下列入口。每个入口校验前序任务，`--protocol SHA256` 可以固定使用某次协议；更改模型、路由代码、可选 profile 配置或归档依赖会产生新协议。系统为测试解锁重新核对当前输入和验证产物。

| 入口 | 输入与输出 |
| --- | --- |
| `build_oof_stage16.py --dataset mosi` | 5 次内折选轮、10 次外折重训、ID 对齐与合并。支持 `--role inner/T1/T2 --fold 0..4` 或 `--role merge` |
| `fit_routes_stage16.py --dataset mosi` | CPU 拟合所有模型族，导出参数、训练均值门和最优性证书 |
| `eval_routes_stage16.py --dataset mosi --seed 1111` | 默认 valid。导出自然预测、干预预测、指标及供体映射 |
| `profile_stage16.py --dataset mosi` | 在分配的 GPU 实测同一验证样本上的时延、显存、token 和参数统计 |
| `aggregate_stage16.py` | 校验两套数据集完整的验证与成本矩阵，导出 `summary.json`、`summary.md` |

测试发布使用独立的两条命令。协议参数取自已完成的验证 worker 日志。

```bash
"$py" -B scripts/eval_routes_stage16.py --protocol "$PROTOCOL" --unlock-test
"$py" -B scripts/aggregate_stage16.py --protocol "$PROTOCOL" --unlock-test
```

每项任务通过 `O_CREAT | O_EXCL | O_WRONLY` 获取一个 GPFS claim，记录主机、进程和 Slurm 作业。写完并校验所需产物后，原子发布带父任务和文件 SHA256 的 receipt。重启时可以复用完整任务。普通异常和 Slurm 提前发送的 TERM 会释放 claim。若进程遭 SIGKILL，先按 claim 记录核对持有作业和进程已终止，再清理该任务的孤立 claim 并重新运行 worker。

## 无泄漏 OOF 和部署

沿用轻量探针的来源视频五折。对外折 k，T1 使用其余三折训练，在 (k+1) mod 5 早停，以内折 MAE 最早最优轮数为 e_k。随后从预训练基座重新开始，用四个非 held 折训练 e_k 轮。T1 和 T2 的初始化分别为 2026+k、12026+k。每次重训沿用原 20 轮学习率计划，只改变实际停止轮数。折内特征统计仅使用本次拟合样本。生成的 `folds.json` 记录每种角色的 clip 和来源视频 ID。

G 的自然预测复用 Stage 1.5 的五折 G 教师。它的训练轮数来自当时的官方 valid pilot。新增 T1、T2 的选轮完整嵌套在 train 内；历史 G 的选轮来源记录在协议里。部署时 T1 和 G 使用相同部署种子，T2 按 1111 → 2222 → 3333 → 1111 轮换。验证导出检查 ID、观测掩码、标签与选模 MAE。解锁测试后，历史 T 导出缺少逐样本文件哈希，因此从已校验的对应 T checkpoint 前向恢复。

## 路由与比较

所有专家分数均以 y/s 为单位拟合。记 L、H 为线段两端，自由门为 g=b+θᵀx，约束 ‖θ‖₁ ≤ min(b,1−b)，特征在 [−1,1] 内。

* **dual_7b** 使用 L=T1、H=G，输出 L+g(H−L)。MOSI 另设独立保护轨。两端跨零且 G 非零时取下界 ℓ=(|L|+0.1|G|)/(|L|+|G|)，使用有效门 ℓ+(1−ℓ)g；G 为零时输出精确零。该轨的 MOSI 二分类符号逐样本沿用 G。
* **text_pair** 使用 L=T1、H=T2。Text_only 的专家和路由输入均仅需文本；C_pred 的专家仍均为文本，其门可额外读取轻量 A/V 诊断。分别报告两种开销与表现。
* **single_7b** 两个数据集统一使用 b₀+(1+a)G+(2g−1)r。r 为当前视觉探针期望减去训练 OOF 中视觉存在样本的均值，视觉缺失时 r=0。路由特征的线段取 G−r、G+r。对照含 G、G_affine、G_plus_V_round6、可选静态双残差 G_plus_AV 及以下五个门。SmoothL1 的 beta 为 0.1，加 0.005[a²+(2b−1)²+4‖θ‖₂²]，截距自由。SLSQP 解附可行性检查及 Huber 对偶下界。

各族的 S_static、E_score、P_pred、P_cap、C_pred 分别使用 0/6/18/20/20 维。六个基础量为 tanh(L)、有界专家差 u=tanh((H−L)/s_D)、|u|、两端极性差、μ_T、文本双侧概率质量。s_D 为 OOF 专家差标准差，下限 0.10。双侧质量为两侧锚点概率较小者的两倍。每模态的六个附加量为存在位、标准化强度差 h、原点异号对立 o、双侧质量、观测质量、u·h；缺失模态置零。标准化矩使用存在样本，尺度下限 0.15，z 截断于 ±3，h=tanh((z_m−z_T)/2)。P_cap 增加 h_A²、h_V² 作等维可加对照。C_pred 增加 C 与 C·u·(v_A+v_V)/2，其中 v_j=tanh(μ_j/s_j)，o_m=max(0,−v_T v_m)，双模态存在时 C=o_A o_V (1−W₁/2)。

双专家族在样本级使用稀疏 HiGHS LP 最小化平均绝对误差，在最优值的 1e−9 容差内最小化 ‖θ‖₁。静态门的加权中位数最优区间取中点。绝对误差改善、符号指标、是否存在增量路由效应由实际验证结果分别回答。

## 干预与成本

每个 split 内按真实 A/V 存在模式置换，三种子共享供体映射。每个非单例层中排除自配，单例保留原位。20 次置换自由门，继续使用接收者的专家与安全约束。训练均值门也在接收者线上计算。另做 5 次真实 A/V 联合交换，将同一供体的两条变长序列及其长度送入冻结 G，保留接收者文本。每次交换导出冻结接收者自由门、重算门的两种结果；安全下界随实际替换后的 G 计算。所有候选复用同一组原始序列前向。

源视频配对 bootstrap 先在 clip 内对种子差求均值，再对视频有放回重采样 5,000 次。验证汇总同时报告配对区间、正向种子数、最强静态对照、双文本等算力对照以及 F1。测试沿用验证锁定的静态比较对象。

GPU profile 使用批量 1 和 4，各预热 10 次、同步计时 50 次。双流共享一份冻结 Qwen 参数并保留两套独立读出和 LoRA，分别执行两次前向。路由计时包含在线轻量探针和 CPU 决策。数据集提供离线文本特征，默认计时从预处理的特征和 token 开始。若另有对应原始文本编码器，可在所有 worker 启动前统一指定 `STAGE16_TEXT_ENCODER_MOSI` 或 `STAGE16_TEXT_ENCODER_SIMS` 的本地模型目录；独立测量包含分词的编码成本。

| 文件 | 用途 |
| --- | --- |
| `oof/<dataset>/{inner,T1,T2}/fold_k/` | 训练角色、checkpoint、历史与外折预测 |
| `oof/<dataset>/experts_train.pt` | ID 对齐、单位一致的 OOF 专家与诊断表 |
| `fits/<dataset>/<family>/<track>/<variant>/fit.json` | 路由参数、特征统计、训练身份和求解证书 |
| `evaluation/<dataset>/seed_<seed>/<split>/` | 基座预测、donor_g.csv、单元格预测及打乱记录 |
| `costs/<dataset>.json` | 实际设备、批量、流数、吞吐和计时范围 |
| `summary{,_test}.{json,md}` | 验证汇总与显式解锁的测试汇总 |
