# Teammate-aligned rerun v2

This fresh campaign supersedes gamma-zero FMLM results for reproduction comparisons. Earlier outputs remain under their original paths. New outputs: `results/flm/teammate-aligned-v2` on ORCD.

## Matched implementation

Eleven source files from teammate branch `fmlm-quantization`, commit `38b91df8b8b06e9a706c10eacf81a301e832b542`, are copied unchanged under `vendor/teammate_38b91df/fq`. `PROVENANCE.json` records file hashes. The adapters use their checkpoint-compatible model, FlexAttention, gamma-one embedding-space FMLM sampler, quantization definitions and scope (body plus vocabulary embedding/head), NVFP4 GPTQ group-scale updates, damping choices .01/.1 and held-out RTN fallback, and GPT2-large FP32 evaluator with TF32 enabled. FP4 tie-breaking matches their source, rather than the prior implementation's nearest-even rule.

FMLM calibration matches their settings: activation statistics from 8 trajectories each at 1/2/4 steps (batch4, seed1234+steps); Hessians from 32 trajectories each at 1/2/4 steps (batch8, seed777+steps), totaling 229376 tokens per layer; GPTQ covers body plus output head, embedding remains RTN. Sensitivity follows their B8 screener, first-state plus mean-mid-state KL, seeds4321/4322 and custom attention, while generation and GPTQ use FlexAttention.

FLM retains its full-vocabulary FP32 Euler state, original time schedule, epsilon and final denoising. The same model port, quantizers and evaluator are used. Its calibration is intentionally model-specific: statistics from 32/128-step trajectories, and 229376 Hessian tokens from 56 128-step trajectories sampled at tau=0,.25,.5,.75. Sensitivity uses B4 seed4322 at four times in a 32-step trajectory. FLM has no FMLM gamma parameter. Do not describe these trajectory distributions as identical.

Generation uses one continuous CUDA RNG stream seeded 1. FMLM batch8 and FLM batch4 are recorded per run. Main quality configurations use 1024 samples; common-step configurations use 256. The teammate generally used FMLM batch32; changes in batching affect RNG consumption and dynamic activation scales. Software differs: isolated ORCD Python3.11 / PyTorch2.6 CUDA12.4, versus the teammate's Blackwell environment. L40S runs simulate quantization; native Blackwell kernels are not invoked.

## Matrix and gates

Four primary operating points: FLM32/128 and FMLM1/4. Fourteen recipes per point: baseline; INT8; tensor FP8; INT8 SmoothQuant; INT4 weight-only RTN/AWQ; NVFP4 weight-only RTN; NVFP4 W4A4 RTN/GPTQ; INT4 W4A4 AWQ; NVFP4-body GPTQ with FP8 vocabulary; top8/top16 FP8 protection plus GPTQ; top16 protection plus RTN. This is 56 primary configurations. Both models also run at 4/32 steps with baseline, FP8, NVFP4 GPTQ and top16 GPTQ: 16 common-step configurations.

The GPU smoke gate tests checkpoint loading, the model port against upstream, custom versus FlexAttention output KL, quantized forward finiteness, and both samplers. CPU tests compare every state against the upstream FLM and gamma-one FMLM methods exactly. The baseline gate scores FMLM1/4 floating models (1024 samples), requires PPL within 8% of teammate references169.6/110.8 and entropy between4.8 and5.7, and runs a separate 256-sample gamma0/gamma1 faithful-sampler ablation. Passing this gate is a gross reproduction check, not statistical equivalence. Fresh calibration and calibrated-recipe smoke tests gate all subsequent sweeps.

Jobs use L40S and the user's advanced GPU account/QoS. Primary configurations are bundled in pairs, max2 simultaneous jobs; common-step jobs max1. Baseline outputs are reused in the primary matrix, not generated twice. No previous gamma-zero calibration artifact is reused.

## TinyML-style metrics

Each run records parameter count; original FP32 parameter bytes; analytical packed low-bit deployment weight bytes including the teammate's scale-overhead convention; actual resident model tensor-storage bytes; GPU capacity/type; setup and generation peak GPU allocated/reserved GiB; peak process CPU RSS; setup and generation elapsed time; synchronized per-batch sampling latency; first-batch latency; steady p50/p95 batch and amortized per-sample latency; samples/s; tokens/s; and separate CPU transfer time. First two batches are omitted only from steady metrics. Per-sample batch-amortized latency is not batch-one response latency.

GPT2 evaluation is a separate process with separate elapsed time and GPU/CPU memory peaks. Quality records include token-weighted generative PPL, mean unigram entropy and per-sample mean NLL. Token tensors and representative text are retained. Physical QDQ buffers are not packed low-bit weights, so predicted storage and measured runtime memory are kept separate. No energy/power metric is inferred from elapsed time, and no native-kernel acceleration is claimed.
