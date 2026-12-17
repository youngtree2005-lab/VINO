# VINO Stage 2 在 SceneFun3D 上的微调消融

以 [D 组的全量微调](results/full/README.md) 为对照。每个新实验都从同一份 VINO 室内 Stage 2 权重独立初始化。D、E、F、G、H 训练相同的编码器、解码器和分类头。所有学习率均指 OneCycleLR 的峰值。

| 组别 | 更新步数 | 编码器 | 解码器 | 分类头 | 损失 |
| --- | ---: | ---: | ---: | ---: | --- |
| D | 20,000 | 0.00005 | 0.001 | 0.001 | CE + Lovász |
| E | 40,000 | 0.00005 | 0.001 | 0.001 | CE + Lovász |
| F | 20,000 | 0.00005 | 0.0005 | 0.001 | CE + Lovász |
| G | 20,000 | 0.0001 | 0.001 | 0.001 | CE + Lovász |
| H | 20,000 | 0.00005 | 0.001 | 0.001 | CE + Lovász + Tversky |

E 从第一步起按 40,000 步安排 OneCycleLR，预热比例均为 5%。E 检查训练预算与对应调度共同改变后的效果。它在第 20,000 步仍处于较高学习率阶段。F 仅改变 `backbone.decoder.*`，G 仅改变 `backbone` 中其余参数。分类头在 F 中有独立的参数组。

## H 组的损失

对当前裁剪中有正样本的每个前景类别，计算

$$
L_c=1-\frac{TP_c+\epsilon}{TP_c+\alpha_c FP_c+(1-\alpha_c)FN_c+\epsilon}.
$$

这里使用 softmax 概率计算软计数，$\epsilon = 10^{-6}$。`hook_turn` 的 $\alpha$ 为 0.3，增加对漏分的惩罚。`pinch_pull` 为 0.7，增加对误分的惩罚。其余七个前景类别取 0.5。背景为负样本，标签 −1 完全忽略。按裁剪中存在的前景类别取均值，纯背景裁剪的额外项为 0。Tversky 权重固定为 1。H 的总损失不可直接与 D 的总损失比较。

## 共同设置

采用官方 200 个训练场景和 30 个验证场景，种子 42。每步使用一个场景和最多 24,000 个体素。按相同种子打乱每轮的场景顺序，裁剪种子为 42 加当前步数。输入和标签处理、增强、1 厘米体素、48,000 体素验证分块与 [初始实验](README.md) 一致。训练时 AdamW 权重衰减为 0.1，向量和标量参数为 0。梯度范数裁剪上限为 5。

验证使用相同的 32 近邻、2 厘米半径和 10 点最小连通分量。所有实验都使用原始后处理。每隔 4,000 步覆盖全部验证场景，以验证 AP 最高的检查点报告同一时刻的 AP、AP50、AP25。评测还保留第 20,000 步及最后一步，便于对照。E 有 10 次选择机会，其余组各有 5 次。

## 运行

先按 [环境与数据说明](README.md) 准备工作目录、训练集和验证集。以下命令从工作目录执行，代码仓库位于 `exp/`。批量队列会比对 D 组配置、初始化和官方划分，需要先得到 D 组记录。单独运行任一组无需 D 的本地权重。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python exp/test_ablations.py -v
CUDA_VISIBLE_DEVICES="" .venv/bin/python exp/test_export.py -v
mkdir -p logs/efgh
tmux new-session -d -s vino_efgh -c "$PWD" 'exec .venv/bin/python -u exp/ablation_queue.py >>logs/efgh/queue.log 2>&1'
tail -n 15 logs/efgh/queue.log
cat logs/efgh/status.json
```

队列只查询和调度物理 GPU 4、5。使用 UUID 隔离每个进程，连续两次观测到卡可用并通过文件锁检查后启动。卡空闲，或仅有平台的 `/usr/local/libexec/gpu-occupier` 且仍有至少 10 GiB 可用显存时，队列才调度。平台服务始终保留。每个组先测试一次梯度更新，再训练，随后核验权重 SHA-256 并重新加载评测。输出写入 `runs/full/<组别>/`。中断后检查日志，确认旧进程已退出再重启队列。训练从最近的 `last.pth` 恢复，每 500 步保存一次。

需要单独运行 F 时可以在队列停止、GPU 5 空闲时执行以下命令。其他组使用相应组名即可。

```bash
bash exp/gpu.sh 5 exp/train.py F
sha256sum runs/full/F/best.pth > runs/full/F/sha256.txt
bash exp/gpu.sh 5 exp/validate.py F
```

## 独立计分与对照

使用官方工具生成 `cache/official-full-gt` 后可执行下面的完整评测。每次只展开一组掩码以控制主机内存。检查结果时，A 和 D 取自之前的初始实验，E 至 H 取自本次消融。

```bash
export PYTHONPATH=scenefun3d CUDA_VISIBLE_DEVICES=""
for g in A D E F G H; do
  folder="runs/full/$g"
  step=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_step"])' "$folder/finished.json")
  .venv/bin/python -m eval.functionality_segmentation.evaluate \
    --gt_dir cache/official-full-gt --pred_dir "$folder/pred-$step" > "$folder/official.txt"
done
.venv/bin/python exp/compare_ablations.py --hash-weights
.venv/bin/python exp/scene_sensitivity.py
```

对照程序检查每个评测点的九类分数、全部 561 个标注实例、训练日志连续性、学习率曲线、采样日志、最佳模型选择、重载误差和官方输出。训练使用单个种子，部分超参数的设计参考了前一轮验证误差。公开验证集同时用于选择检查点，结果只说明这次验证表现。

`scene_sensitivity.py` 对固定检查点的预测再做 30 次配对复算。每次从两组中去除同一个场景，按剩余的 29 个场景整体计分。该检查用于判断差值是否依赖于单个场景，不重新训练或挑选检查点，也不提供不同训练种子间的统计显著性。
