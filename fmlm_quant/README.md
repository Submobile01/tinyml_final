# FMLM 量化与推理加速（OpenWebText）

这个分支是课程 Project 5（LLM Quantization and Serving）的 FMLM 部分。我们对 Flow Map Language Model（[FMLM-B-OWT](https://huggingface.co/david3684/FMLM-B-OWT)，1.7 亿参数）做低比特量化，并从四个方面评估：

- 模型大小
- GPU 显存
- 生成速度
- 生成质量（Gen PPL，越低越好）

**结论：** 用 FP8 量化后，质量与原模型相同。权重比官方 FP32 模型小 3.7 倍，batch 16 时生成速度是官方实现的 8.2 倍，峰值显存是官方的 1/11。全部 4 位（NVFP4 + GPTQ）的版本小 6.1 倍，1 步 Gen PPL 183.1，在 1、2、4 步都优于 FMLM 论文表 13 中所有已发表的少步语言模型。

完整报告见 [`REPORT.md`](REPORT.md)。它包括：

- 所有量化方法的对比
- 混合精度和 GPTQ 的分析
- 推理速度的来源
- 复现检查和局限

## 主结果（真实 GPU 内核，batch 16）

“比 FP32 小”是和官方发布的 FP32 权重（647 MiB）比。

| 配置 | 权重 MiB | 比 FP32 小 | 峰值显存 GiB（1 步 / 4 步） | ms/样本（1 步 / 4 步） | 1 步比官方快 | Gen PPL 1 步 | Gen PPL 4 步 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方实现（FP32 权重 + BF16 autocast，论文采样器） | 647 | 1.0× | 8.34 / 17.54 | 19.9 / 92.4 | 1.0× | 169.6 | 111.9 |
| BF16（我们的推理栈） | 328 | 2.0× | 0.70 / 0.95 | 3.0 / 15.1 | 6.6× | 170.2 | 110.9 |
| W8A8-FP8（全部层，含词表层） | 174 | 3.7× | 0.75 / 1.03 | 2.4 / 14.2 | 8.2× | 168.9 | 111.9 |
| 4 位 + 16 个敏感层 FP8 + GPTQ | 153 | 4.2× | 0.72 / 1.19 | 2.5 / 14.2 | 8.1× | 176.0 | 118.2 |
| 4 位 + 8 个敏感层 FP8 + GPTQ | 146 | 4.4× | 0.73 / 1.26 | 2.4 / 14.2 | 8.1× | 181.7 | 123.9 |
| 全部 4 位 NVFP4 + GPTQ | 106 | 6.1× | 0.63 / 1.05 | 2.5 / 14.0 | 7.9× | 183.1 | 132.3 |

## 与已发表的少步语言模型对比（Gen PPL / 熵）

基线数字来自 [FMLM 论文](https://arxiv.org/abs/2602.16813)表 13，评测协议相同。

| 模型 | 权重 | 1 步 | 2 步 | 4 步 |
| :--- | ---: | ---: | ---: | ---: |
| MDLM + SDTT | ≈170M 参数，未量化 | 1,260.9 / 5.26 | 877.2 / 5.34 | 339.7 / 5.38 |
| MDLM + Di4C | ≈170M 参数，未量化 | 1,298.8 / 5.29 | 758.2 / 5.35 | 239.3 / 5.40 |
| Duo + DCD | ≈170M 参数，未量化 | 5,743.3 / 6.02 | 891.2 / 5.41 | 250.9 / 5.37 |
| Duo + Di4C | ≈170M 参数，未量化 | 370.5 / 3.92 | 210.2 / 4.63 | 154.7 / 4.85 |
| FMLM（论文） | 170M 参数，FP32 | 168.3 / 5.17 | 133.3 / 5.25 | 111.3 / 5.26 |
| **FMLM + FP8**（我们） | 174 MiB | 168.3 / 5.16 | 134.6 / 5.29 | 111.3 / 5.36 |
| **FMLM + 4 位（16 层 FP8）+ GPTQ**（我们） | 153 MiB | 175.9 / 5.16 | 142.3 / 5.28 | 119.2 / 5.36 |
| **FMLM + 全部 4 位 + GPTQ**（我们） | 106 MiB | 182.0 / 5.16 | 150.9 / 5.28 | 132.0 / 5.36 |

![与已发表的少步模型对比](report/fig_vs_baselines.png)

## 目录

| 路径 | 内容 |
|---|---|
| `fq/model.py` | FMLM 的 DiT 网络（与官方实现逐层对应）。注意力有两个后端：精确实现，以及融合了 softcap 的 FlexAttention |
| `fq/luts.py` | 官方的时间重参数化查找表（tau ↔ t） |
| `fq/sampler.py` | 采样器有三种：<br>1. `sample_faithful`：官方采样器的逐行移植<br>2. `sample_fast`：分布上完全等价的快速采样器，不生成 (B, L, V) 大张量<br>3. `fused=True`：把输出层 → softmax → 词表嵌入编译成一个图 |
| `fq/genppl.py` | 官方 Gen PPL 和熵的移植：GPT-2 Large 评分，FP32 加 TF32 |
| `fq/quant.py` | 量化模拟：<br>- 格式：INT8、FP8、INT4、NVFP4、MXFP4<br>- 方法：RTN、SmoothQuant、AWQ、Hadamard 旋转、保留离群通道 |
| `fq/gptq.py` | NVFP4 网格上的 GPTQ。H 由约 23 万个 token 累积，每层按留出数据上的误差在 RTN 和 GPTQ 之间选择 |
| `fq/plans.py` | 所有命名的量化方案 |
| `fq/calib.py`、`fq/screen.py` | 校准统计，以及快速 KL 筛选。校准只用模型自己的采样轨迹，不需要文本数据 |
| `fq/kernels.py`、`fq/nvfp4.py` | 真实低精度内核：<br>- FP8（`torch._scaled_mm`）<br>- NVFP4（Blackwell 的块缩放 FP4 GEMM，用自定义算子封装，`torch.compile` 可以把它和相邻算子融合）<br>- INT8 |
| `fq/deploy.py` | 把模型换成真实内核，支持逐层混合精度和 GPTQ 权重 |
| `jobs/job_*.py` | 每一步实验一个脚本，执行器按文件名顺序运行 |
| `jobs/archive/` | 被替代或失败的尝试：<br>- GPTQ 第一版（校准数据太少，过拟合）<br>- CUDA graphs 尝试<br>保留在这里供参考，执行器不会运行它们 |
| `runner.py`、`start_runner.bat` | 执行器。双击 `start_runner.bat` 后，它会依次运行 `jobs\` 里的脚本，日志写在 `logs\` |
| `results/` | 原始结果：<br>- `evals.jsonl` / `evals_summary.csv`：每次 Gen PPL 评测一行<br>- `bench.json`：速度和显存<br>- `screen_*.json`：KL 筛选和敏感度<br>- `micro.json`：GEMM 微基准<br>- `gptq_report.json`：逐层 GPTQ 误差<br>- `samples/*_examples.txt`：每个方案生成的示例文本 |
| `logs/` | 每个任务的运行日志 |
| `REPORT.md`、`report/` | 实验报告，以及报告里的表格和图 |

## 如何复现

1. 准备环境：Windows、Python 3.13、NVIDIA Blackwell GPU。FP8/FP4 内核需要 sm_120，我们用的是 RTX PRO 4500，32 GB。
2. 把这个文件夹放到任意磁盘。
3. 双击 `start_runner.bat`，执行器会依次运行 `jobs\` 里的全部脚本：
   - `job_000_setup.py`：创建 `.venv`，安装 PyTorch 2.14（cu130）、transformers 4.57.3 等依赖。
   - `job_001_download.py`：下载 FMLM-B-OWT、GPT-2 分词器和 GPT-2 Large。
   - 其余脚本：按顺序跑完全部实验，结果写到 `results\`。全部跑完约 4–5 小时。
4. 想重跑某一步：把对应脚本放回 `jobs\`，执行器会自动运行它。跑完的脚本会被移到 `jobs\done\`。

Gen PPL 使用 1024 个样本和固定随机种子 1，所以各方案之间是配对比较，误差约 ±1.5%。

## 大文件下载（GitHub Release）

两个大文件没有放进 git，而是放在本仓库的 Release [`fmlm-quant-data-v1`](https://github.com/Submobile01/tinyml_final/releases/tag/fmlm-quant-data-v1) 里。Release 和仓库一样是 private，只有仓库成员能下载。

| 文件 | 大小 | 内容 |
|---|---:|---|
| [`fmlm_quant_samples.zip`](https://github.com/Submobile01/tinyml_final/releases/download/fmlm-quant-data-v1/fmlm_quant_samples.zip) | 165 MB | `results/samples/*.pt`：每次 Gen PPL 评测生成的 token，共 101 个文件 |
| [`fmlm_quant_calib_stats.zip`](https://github.com/Submobile01/tinyml_final/releases/download/fmlm-quant-data-v1/fmlm_quant_calib_stats.zip) | 236 MB | `results/calib_stats.pt`：量化用的校准统计 |

下载后放进 `fmlm_quant/` 文件夹，在这个文件夹里解压，文件会自动放到 `results/` 下的对应位置：

- Windows（PowerShell）：`Expand-Archive fmlm_quant_samples.zip -DestinationPath .`
- macOS / Linux：`unzip fmlm_quant_samples.zip`

不下载也可以重新生成：`calib_stats.pt` 运行 `job_004_screen.py`；token 文件重新运行对应的评测。

Python 环境和模型权重（`.venv`、`.cache`，几 GB）没有上传，运行 `job_000`、`job_001` 会自动创建。
