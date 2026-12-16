# VINO

在 [SceneFun3D Task 1](https://scenefun3d.github.io/documentation/benchmarks/task1/) 上微调 [VINO](https://github.com/AdrianKruse/VINO)。只输入点云的 XYZ、RGB 和估计法向量，预测交互部件的类别、实例掩码和置信度。实验不依赖语言或视频模型。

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
