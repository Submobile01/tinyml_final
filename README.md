# TinyML final project: ELF quantization

Reproduce ELF-B text generation, then measure how quantization changes quality,
model size, GPU memory, and latency. The unquantized baseline is complete;
initial dense INT8 quantization experiments are implemented.

## Baseline result

| Metric | Published ELF-B | Reproduced |
|---|---:|---:|
| Generative perplexity (GPT-2 Large) | 24.1 | **24.5387** |
| Mean unigram entropy | 5.15 | **5.1615** |

1,000 samples; seed 42; 1,024-token sequences; 32-step SDE; gamma 1.5;
self-conditioning guidance 3. FP32 weights with BF16 autocast, generation batch
size 4, evaluation batch size 1, on an RTX 3070 Ti Laptop GPU (8 GB).
These results closely match the published row; they are not bit-for-bit identical.
Saved configuration and metrics: [results/baseline](results/baseline/).

## Setup (Windows PowerShell)

Run commands from this repository's root. Use Python 3.12 and an NVIDIA GPU.
If `.venv-inference` is already set up, skip installation.

```powershell
py -3.12 -m venv .venv-inference
.\.venv-inference\Scripts\Activate.ps1
```

Install a CUDA-enabled PyTorch build compatible with your driver using the
[official installer](https://pytorch.org/get-started/locally/), then:

```powershell
python -m pip install -r ELF/requirements-evaluation.txt
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available()"
python ELF/scripts/download_checkpoint.py
python ELF/scripts/download_evaluator.py
```

Downloads are cached under `.cache/`. The ELF checkpoint is about 837 MB and
GPT-2 Large weights are about 3.25 GB. No training dataset or API key is needed.
The recorded environment is in [ELF/evaluation-environment.json](ELF/evaluation-environment.json).
The original local environment reused PyTorch from `dno`; a fresh installation
does not need that environment.

## Run

```powershell
.\run-inference.ps1                  # Generate one sample
.\run-reproduction.ps1 -Samples 5    # Short generation + evaluation check
.\run-reproduction.ps1               # Full 1,000-sample baseline
```

Each reproduction run creates `ELF/outputs/elf_b_owt_.../` containing
`samples.jsonl`, `run.json`, and `ppl_metrics.jsonl`. To score an existing run:

```powershell
.\run-evaluation.ps1 -InputFile ELF/outputs/<run-folder>/samples.jsonl
```

For quantization comparisons, keep the checkpoint, seed, sampler, sample count,
batch sizes, and evaluator fixed. Compare perplexity and entropy together;
lower perplexity alone does not establish better text quality.
See [evaluation details](ELF/EVALUATION.md) for the full protocol.

For opt-in weight-only INT8 and dynamic W8A8 experiments, including paired velocity
error and trajectory drift, see [quantization instructions](ELF/QUANTIZATION.md).
The portable backends dequantize INT8 values for floating-point compute. W8A8 also
supports an opt-in native CUDA INT8 matrix multiplication backend:
`-Quantization w8a8 -QuantBackend native`.

For the static-calibration TensorRT velocity-network experiment, see
[TensorRT instructions](ELF/TENSORRT.md).

## Source and repository contents

Based on the official [ELF PyTorch implementation](https://github.com/lillian039/ELF/tree/pytorch_elf),
upstream commit `b29d8833609e9ab7f67cd9da39435ac5cea04837`.
Retain the upstream [MIT license](ELF/LICENSE).

Commit source, launchers, dependency files, documentation, and `results/`.
Environments, downloaded weights, caches, and generated `outputs/` are ignored.
`ELF/` is included as ordinary source in this repository, not a submodule.
Its upstream Git history was backed up separately before creating the project repository.
