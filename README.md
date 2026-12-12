# Distill First, Quantize Better

**MIT 6.5940 · TinyML and Efficient AI Computing · Group 3 · Fall 2026**

[Project poster](poster/poster.pdf) · [Results](data/) · [Reproduce the experiments](experiments/README.md)

Can a four-step flow language model retain its quality at 4 bits? We center and scale activations before NVFP4 quantization, then fold the transformation into the model so it adds no inference steps. On FMLM-B, this cuts the generative perplexity penalty **from 20.2% to 7.9%** compared with GPTQ alone.

| What we measured | Result |
| --- | --- |
| **Quality at 4 bits** | With the same quantization method, Gen PPL rose **7.9%** for the four-step student and **44.9%** for the 128-step teacher, each relative to its BF16 baseline. |
| **Sampling speed** | Four-step FMLM-B sampled **33.6× faster** than 128-step FLM-B at comparable BF16 quality, taking 12.4 vs 416.4 ms per sample. |
| **Deployment** | NVFP4 made FMLM-B weights **3.1× smaller** (328 → 106 MiB). With real FP4 kernels, the Gen PPL penalty was **7.4%** and sampling took 14.2 vs 15.2 ms in BF16. |

## Guide to the poster

| Section | What it shows | Code | Data | Figure |
| --- | --- | --- | --- | --- |
| **1 · Distillation meets quantization** | How a flow map skips intermediate steps | [Model](experiments/fq/model.py) · [Sampler](experiments/fq/sampler.py) | [Lee et al., Fig. 2](https://arxiv.org/abs/2602.16813) | [Overview](poster/figures/overview.pdf) |
| **2 · Fewer calls, smaller quality penalty** | The teacher and student under the same two NVFP4 recipes | [FLM](experiments/jobs_v2/v2_flm.py) · [FMLM](experiments/jobs_v2/v2_run.py) | [Comparison](data/section2_comparison.csv) | [Fig. 1](poster/figures/fig1_comparison.pdf) |
| **3 · Center and scale before quantizing** | How centering and scaling each contribute to the gain | [Folding](experiments/fq/fold.py) · [Sequential GPTQ](experiments/fq/gptq_aa.py) | [Ablation](data/section3_ablation.csv) | [Fig. 2](poster/figures/fig2_ablation.pdf) |
| **4 · The gain persists across steps** | One transformation keeps the penalty near 8% across 4, 8 and 16 steps | [Step sweep](experiments/jobs_v2/v2_run.py) · [Scoring](experiments/fq/genppl.py) | [1–16 steps](data/section4_steps.csv) | [Fig. 3](poster/figures/fig3_steps.pdf) |
| **5 · Memory and latency** | Sampling time, deployed weights and real FP4 inference | [Benchmark](experiments/jobs_v2/benchmark.py) · [Kernels](experiments/fq/nvfp4.py) | [Efficiency](data/section5_efficiency.csv) | [Fig. 4](poster/figures/fig4_efficiency.pdf) |

## Code availability

The [experiment code](experiments/) covers calibration, quantization, sampling, GPT-2 Large evaluation and deployment. Our final method is `DC+AWQ3+SYM`. The [reproduction guide](experiments/README.md) lists the commands and model checkpoints.

## Data availability

The [four CSV files](data/) contain every plotted result. Figures 1–3 report Gen PPL relative to BF16 with paired 95% bootstrap intervals over 1,024 samples per setting. Figure 4 uses batch 32. The Section 1 illustration is adapted from [Lee et al.](https://arxiv.org/abs/2602.16813).

To redraw all four charts from the repository root on a CPU, run

```bash
python -m pip install matplotlib
python poster/make_figures.py
```

The [plotting script](poster/make_figures.py) writes vector PDFs to `poster/build/`.

## Poster

[Download PDF](poster/poster.pdf) · [LaTeX source](poster/poster.tex)

[![Group 3 poster for Distill First, Quantize Better. Click to open the full-resolution PDF.](poster/preview.png)](poster/poster.pdf)
