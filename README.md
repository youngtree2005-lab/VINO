# VINO

[微调消融结果与对照](results/ablations/README.md) · [消融方案与运行方法](ABLATIONS.md) · [初始四组验证结果与曲线](results/full/README.md) · [实验记录与失败案例](results.md) · [小样本训练日志](results/pilot)

在 [SceneFun3D Task 1](https://scenefun3d.github.io/documentation/benchmarks/task1/) 上微调 [VINO](https://github.com/AdrianKruse/VINO)。只输入点云的 XYZ、RGB 和估计法向量，预测交互部件的类别、实例掩码和置信度。实验不依赖语言或视频模型。

2026-12-18 完成四组消融。E 组将训练和 OneCycleLR 计划延长至 40,000 步，在 30 个验证场景上取得 **AP 16.516、AP50 27.007、AP25 34.195**。本仓库的 Volt-B 基线训练了 20,000 步。在 20,000 步预算内，VINO 各方案中 G 的 AP 最高，H 的 AP50 和 AP25 最高。[查看分数、逐类变化与复核结果](results/ablations/README.md)。

2026-12-17 初始实验使用官方 200 个训练场景和 30 个验证场景。VINO Stage 2 全量微调在第 20,000 步取得 AP 10.266、AP50 19.011、AP25 32.492。以下为初始四组设置。

| 组别 | 初始化 | 可训练部分 |
| --- | --- | --- |
| A | [Volt-B](https://github.com/YilmazKadir/Volt) ScanNet200 | 骨干、解码器和分类头 |
| B | [VINO 室内 Stage 2](https://huggingface.co/adrkruse/VINO) | 线性分类头 |
| C | VINO 室内 Stage 1 | 骨干、解码器和分类头 |
| D（主实验） | VINO 室内 Stage 2 | 与 C 相同 |

## 环境和数据

在空工作目录运行以下命令。需要 Linux x86-64、支持 CUDA 12.8 的驱动、Git、curl、uv 和 Bash。本次运行使用 Python 3.12、PyTorch 2.8.0 和 FlashAttention 2.8.3.post2。脚本按物理卡 UUID 选择 4 或 5，拒绝其他设备。

```bash
git clone https://github.com/youngtree2005-lab/VINO.git exp
bash exp/bootstrap.sh
bash exp/gpu.sh 4 exp/models.py D
OMP_NUM_THREADS=5 .venv/bin/python exp/prepare.py --pilot --workers 3
```

`models.py` 直接载入上游骨干、解码器和损失函数，校验权重哈希与缺失参数。单步检查使用合成数据，仅用于确认梯度和参数更新。准备脚本读取[官方划分和标注](https://github.com/SceneFun3D/scenefun3d)，调用 Volt 的预处理函数，额外将 exclude 区域设为忽略标签。去掉 `--pilot` 可处理全部 200 个训练场景和 30 个验证场景。测试集不参与训练。数据和权重保存在仓库外，请遵循上游使用条款。

## 运行实验

从工作目录运行。两个 GPU 可以独立执行任务，每张卡上的命令依次执行。以下为小样本的实际设备分配，已完成的任务会跳过。

```bash
.venv/bin/python exp/test_export.py
bash exp/gpu.sh 4 exp/train.py D --pilot
bash exp/gpu.sh 5 exp/train.py B --pilot
bash exp/gpu.sh 5 exp/train.py C --pilot
bash exp/gpu.sh 4 exp/train.py A --pilot
```

确认小样本结果后，可用下面的命令继续下载、预处理和训练完整划分。需要 tmux 和 flock。中断后重新执行相同命令即可从最近的 `last.pth` 续训。可在 `logs/pipeline.log` 中查看进度，在 `logs/full-D.log` 等文件中查看各组的损失和评测结果。只准备数据时，给 `pipeline.py` 加上 `--data-only`。

```bash
tmux new-session -d -s vino_sf3d "cd $PWD && OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 flock -n pipeline.lock .venv/bin/python -u exp/pipeline.py >>logs/pipeline.log 2>&1"
tail -n 10 logs/pipeline.log
```

完整训练在四组小样本都通过且 230 个场景准备完成后启动。物理 GPU 4 依次运行 D、B，GPU 5 依次运行 C、A。每组 20,000 次更新，每 500 步保存断点，每 4,000 步覆盖全部验证场景，按 AP 选取最优权重。各组输出位于 `runs/full/<组别>/`。服务器可直接下载原始数据，也可接收 SFTP 逐文件上传到 `raw/<场景编号>/` 的官方数据。可选的本机传输程序在上传完一个场景后更新 `logs/relay.progress`，服务器在 8 分钟没有进展后恢复直接下载。

## 训练与评测设定

- 每步取一个场景，75% 概率以有标注的前景点为中心，其余均匀采样。随机绕 z 轴旋转、镜像和缩放，1 厘米体素化后最多保留 24,000 个点。C、D 的采样顺序与增强种子相同。VINO 使用 RGB / 255 − 0.5，Volt 使用 RGB / 255。都拼接三维法向量。验证时按 5 厘米 token 边界切分大场景，每块最多 48,000 个体素，单次推理。
- 背景为 0，动作类别为 1–9，忽略标注为 −1。交叉熵包含 0.1 标签平滑与 0.1 背景权重，另加 Lovász 损失。AdamW 配合 OneCycleLR。A 的峰值学习率为 0.0003，B 为 0.001，C、D 的编码器为 0.00005，其余为 0.001。C、D 只改变室内预训练检查点。没有使用 ScanNet 教师。
- A 使用 Volt 官方骨干和 ScanNet200 的 EMA 参数初始化。为统一显存与计算预算，四组采用相同的单场景采样和分块推理。A 未采用官方批量 16、场景混合、训练期 EMA 或多次增强推理，不能作为 Volt 官方论文数值的复现。
- 聚类使用同类近邻图，最多 32 个邻居、半径 2 厘米、最少 10 个点，置信度取实例内点的平均类别概率。还原原始 PLY 点序并写出 RLE 掩码。流式调用官方 `assign_instances_for_scan`、`evaluate_matches` 和 `compute_averages`，包含零预测场景。官方 AP 取 0.50 至 0.90、步长 0.05 的阈值均值，另列 AP50 和 AP25。

可用原版官方命令独立复核本次小样本。完整数据下逐场景流式评测可以减少内存占用。

```bash
echo 421254 > cache/oneval.txt
export PYTHONPATH=scenefun3d
.venv/bin/python -m eval.functionality_segmentation.prepare_gt_val_data --data_dir raw --val_scenes_list cache/oneval.txt --out_gt_dir cache/official_gt
cmp cache/official_gt/421254.txt processed/val/421254/gt.txt
for group in A B C D; do
  .venv/bin/python -m eval.functionality_segmentation.evaluate --gt_dir cache/official_gt --pred_dir "runs/pilot/$group/pred-160"
done
```

## 从检查点复核与生成完整报告

以下命令从工作目录运行。若单独执行了训练，先在对应的运行目录内生成校验文件。完整任务的 `pipeline.py` 会自动生成该文件。`validate.py` 会核对哈希、检查划分、重新推理并将 AP、AP50、AP25 与已保存指标逐项比较，允许的绝对误差为 0.001 个百分点。

```bash
(cd runs/pilot && sha256sum D/best.pth > D/sha256.txt)
bash exp/gpu.sh 4 exp/validate.py D --pilot
.venv/bin/python exp/report.py --pilot-check --runs runs/pilot
```

四组完整训练都结束后，运行 `.venv/bin/python exp/report.py`。程序会检查实际场景编号、训练步数、日志连续性、分类别均值和最佳检查点记录，写入 `exp/results/full/summary.json` 并更新 `exp/results.md`。若从服务器复制记录到本地，可用 `--runs` 和 `--lists` 分别指定运行记录目录及官方划分目录。

用官方命令直接复核完整验证集时，在工作目录运行以下命令。评测会在内存中展开整套实例掩码，逐组运行可降低内存峰值。

```bash
export PYTHONPATH=scenefun3d
.venv/bin/python -m eval.functionality_segmentation.prepare_gt_val_data \
  --data_dir raw --val_scenes_list scenefun3d/benchmark_file_lists/val_scenes.txt \
  --out_gt_dir cache/official-full-gt
for group in A B C D; do
  step=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["best_step"])' "runs/full/$group/finished.json")
  .venv/bin/python -m eval.functionality_segmentation.evaluate \
    --gt_dir cache/official-full-gt --pred_dir "runs/full/$group/pred-$step"
done
```
