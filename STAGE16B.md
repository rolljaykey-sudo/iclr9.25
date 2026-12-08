# Stage 1.6B 单次前向双读出

两个读出共享一次 Qwen2.5-7B 因果前向和同一套全层 Q/V LoRA。输入按 BOS、原文、文本提示、模态包装及八个 A/V 槽、多模态提示排列。文本头读取首个提示的末尾，多模态头读取第二个提示的末尾。原始缺失传感器对应的槽使用注意力掩码；存在模态的随机端点使用可见 Null 插值。计算成本应以实际 token 长度、GPU 时延及显存衡量。

MOSI 两头采用 scalar，CH-SIMS 两头采用 HL-Gauss。默认目标为 0.5 L_t + 0.5 L_m，保持共享梯度与梯度裁剪量级可比较；AdamW 实际步幅仍由动量、二阶矩和裁剪决定。视觉对照增加 0.2 倍归一强度 SmoothL1，使用观测存在的视觉样本及训练总标签。预检包括文本因果独立性、多模态敏感度、参数梯度和轻量 checkpoint 恢复。

## 入口

在项目根目录使用已安装的解释器。CPU 套件复制旧测试及其只读缓存至临时 checkout，还会在真实工程目录核验 Stage 1.6A 的封签指纹。

```bash
py=/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python
"$py" -B scripts/test_s16b.py
```

以下生产入口在已分配的 GPU 中运行。多个相同 worker 共享 GPFS 任务认领。Slurm 模板为 `scripts/job_s16b_worker.slurm`。默认 pilot 只训练 aux=0，`--all-aux` 将 0 与 0.2 两套预检和 pilot 放入同一队列。每套 pilot 使用 seed 1111，并导出逐样本 t/m、各自 MAE/F1/Corr、误差互补性和单模型时延。

```bash
"$py" -B scripts/preflight_s16b.py --dataset mosi
"$py" -B scripts/worker_s16b.py --phase pilot --all-aux
```

审阅 pilot 后，每个数据集显式选择一个配置。下面的 0 是命令示例。锁定命令只接受已封签 pilot；相同协议内再次选择不同配置会失败。无阈值的结构指标由审阅者决定是否推进。

```bash
"$py" -B scripts/lock_s16b.py --dataset mosi --aux-vision-weight 0
"$py" -B scripts/lock_s16b.py --dataset sims --aux-vision-weight 0
"$py" -B scripts/worker_s16b.py --phase full
```

Full 阶段按官方 train 的来源视频五折运行。对外折 k，用其余三折拟合、在 (k+1) mod 5 内折上按两个头原量纲 MAE 的平均值早停，选最早最优轮。重新初始化基座，在四个非 held 折按所选轮数重训一次，保留完整 20 轮学习率计划。每个数据集十次训练同时收集两个头的外折预测。部署侧复用已锁定的 seed 1111 checkpoint，并补训种子 2222、3333。

## 路由与验证

所有分数在归一化强度空间拟合。校准多模态分数为 m̃ = b₀+(1+a)m+β I_V(μ_V−mean_V)。候选特征为 0/6/12/18/20/20 维，对应 S_static、E_score、V_corrob、P_pred、P_cap、C_pred。V_corrob 在基础六维上增加视觉存在、分歧、对立、歧义、质量及专家分歧与视觉分歧的乘积。路由输出 t+g(m̃−t)，其中 g 为自由截距的标准化 Sigmoid。每个 CV 训练折独立学习视觉校准、探针均值与尺度、路由特征的中心与尺度，按 pooled clip MAE 在五个 train held 折上选 L2 惩罚。常数门参与比较，最终重新拟合全 train OOF。报告还含 t_only、m_only 和 m_tilde。

MOSI 输出 plain、safe_tilde 和 safe_m。前者使用原始混合，后两者分别保持各自锚的极性，零锚给出精确零。阅读打乱结果时，门值指保护之前的自由门。不同消融与部署种子共享同 split 的供体方案，5 次真实 A/V 交换同时替换序列和长度，20 次门值置换保留接收者专家。汇总给出静态、视觉互证、等维可加项与三元项的逐样本配对差异。跨种子先取 clip 平均，再按来源视频 bootstrap。源视频复用的官方 CH-SIMS valid 应按新片段泛化解释。

`outputs_stage16b/<protocol>/` 内的 preflight、pilot、locks、oof、deploy、fits、evaluation、costs、summary 和 receipts 分别存储对应结果。新代码、旧封签身份及前序产物哈希共同绑定协议。跨节点 claim 采用 O_CREAT|O_EXCL，异常退出时释放；若进程遭 SIGKILL，应按 claim 中的主机和作业号确认进程已结束后再处理孤立 claim。

默认完整队列止于验证封签。两套数据集的验证、成本汇总及全部前置 receipt 核验通过后，使用具体协议摘要进行独立测试发布。

```bash
"$py" -B scripts/eval_s16b.py --protocol "$PROTOCOL" --unlock-test
"$py" -B scripts/aggregate_s16b.py --protocol "$PROTOCOL" --unlock-test
```
