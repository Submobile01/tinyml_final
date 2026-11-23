# Dense INT8 post-training quantization

Inference-only experiments on the pretrained ELF-B OpenWebText EMA checkpoint.
The normal floating-point entry point is unchanged unless a quantization option
is supplied. No retraining, sparsity, or pruning is used.

## What is quantized

All `nn.Linear` weights reached by the velocity network are converted to dense
INT8 using one FP32 scale per output channel:

`s[o] = max(abs(W[o, :])) / 127`, `Q = clamp(round(W / s), -127, 127)`.

Zero rows use scale 1. Biases, normalization, learned tokens, and the standalone
decoder `proj_kernel` / `unembed_kernel` matrices remain FP32. ELF shares its
transformer with final token decoding, so the converted backbone also affects
that decoding pass. This is not full-model integer inference.

- **W8:** INT8 weight storage; usual floating-point activations.
- **W8A8:** same weights plus dynamic per-token activation quantization, using
  absmax over the input-feature dimension on every Linear call. Activations are
  rounded/clamped to INT8, then dequantized to their original floating dtype.
  There are no static activation scales and therefore no calibration dataset.

The default `dequant` backend uses **dequantization followed by floating-point `F.linear`**, respecting the
repository's BF16 autocast and FP32 input/output projections. No native INT8 GEMM
is used. W8A8 is a quantization-error simulation, not an accelerated integer
backend. Dequantized weights are temporary, not persistently cached. Checkpoint
compression must not be interpreted as a proportional runtime-memory reduction.

### Native W8A8 backend

Select `--quant-backend native` (PowerShell: `-QuantBackend native`) with W8A8.
It reuses the exact same stored INT8 weights and FP32 scales, dynamically quantizes
activations, and calls **`torch._int_mm` on CUDA**. Dot products accumulate in INT32;
activation/weight scales and bias are applied in FP32. The output is then cast to
BF16 under autocast, or retained as FP32 in ELF's input/output projections. Latent
updates remain FP32. There is no floating-point GEMM fallback.

Inputs are flattened to 2D. Dimensions are zero-padded to multiples of 32 (at
least 32 rows), then outputs are trimmed. This supports single-row timestep/CFG
embeddings and nonaligned sequence lengths. Transposed/padded INT8 weights are
cached as column-major views after first use as nonpersistent buffers; no dequantized weight cache is
kept. The column-major layout enables the observed INT8 Tensor Core GEMM kernel
on this GPU. The cache increases runtime memory but is not saved in checkpoints.

`torch._int_mm` is a private PyTorch API. This implementation is tested on
PyTorch 2.12.1+cu132 and the RTX 3070 Ti Laptop GPU; other builds require the same
tests. The simulated and native paths need not be bit-identical: the simulated
path rounds dequantized operands to BF16 during GEMM, whereas native INT8 uses
exact INT32 accumulation and rescales its result before the output cast.

## Reproduce (project-root PowerShell, existing environment)

```powershell
# Correctness checks
.\.venv-inference\Scripts\python.exe ELF/scripts/test_quantization.py

# Export W8 and reload it before inference
.\run-inference.ps1 -Quantization w8 -ExportQuantized ELF/outputs/int8/w8.pt -OutputDirectory ELF/outputs/int8/w8_export

# Reload the saved checkpoint through the same entry point
.\run-inference.ps1 -Quantization w8 -QuantizedCheckpoint ELF/outputs/int8/w8.pt -OutputDirectory ELF/outputs/int8/w8_reload

# Export/reload W8A8
.\run-inference.ps1 -Quantization w8a8 -ExportQuantized ELF/outputs/int8/w8a8.pt -OutputDirectory ELF/outputs/int8/w8a8_export

# Native INT8 multiplication, reusing an existing W8A8 checkpoint
.\run-inference.ps1 -Quantization w8a8 -QuantBackend native -QuantizedCheckpoint ELF/outputs/ptq_int8_first/checkpoints/w8a8.pt -OutputDirectory ELF/outputs/int8/native

# Or export a new checkpoint that records native as its preferred backend
.\run-inference.ps1 -Quantization w8a8 -QuantBackend native -ExportQuantized ELF/outputs/int8/native.pt -OutputDirectory ELF/outputs/int8/native_export

# Paired comparison: exports both modes, reloads, samples, diagnoses and scores
.\.venv-inference\Scripts\python.exe ELF/scripts/compare_quantization.py --samples 16 --diagnostic-samples 4 --output ELF/outputs/ptq_int8_first

# Include native W8A8 as a fourth mode in the paired comparison
.\.venv-inference\Scripts\python.exe ELF/scripts/compare_quantization.py --include-native --samples 16 --diagnostic-samples 4 --output ELF/outputs/ptq_native_int8

# Inspect actual operator dispatch on CUDA
.\.venv-inference\Scripts\python.exe ELF/scripts/audit_quantization_backend.py
```

The comparison uses the existing cached ELF-B checkpoint, T5 tokenizer, and
GPT-2 Large evaluator. No new dependencies are required. Use a new `--output`
directory for another run; otherwise these artifacts are replaced.

## Comparison protocol

- 32-step SDE by default, original logit-normal schedule, gamma 1.5, SC-CFG 3,
  sequence length 1024, batch size 1. `--steps 64` selects gamma 1.0.
- Evaluation seeds 4200 onward; two warm-up trajectories per mode use separate
  seeds 900001 and 900002. No prompts: this checkpoint generates unconditional text.
- Identical schedule, initial noise, zero conditioning, and every subsequent SDE
  noise tensor across modes (CUDA RNG replay). Each mode keeps its own evolving
  latent and self-conditioning prediction.
- Local velocity error uses each quantized model on the **same baseline SDE
  evaluation state** `z_back`, timestep and previous self-conditioning output.
  ELF predicts `x`; velocity is `(x-z)/max(1-t,t_eps)`.
- Drift is measured after each update, separately from local error. Both latent
  RMS and self-conditioning MSE are recorded. Latent updates are checked as FP32.
- `trajectory_metrics.jsonl` contains every diagnosed timestep. Summary velocity
  RMSE aggregates squared errors over diagnosed samples and timesteps; relative
  RMSE divides total error energy by baseline velocity energy. Final drift is
  the RMS over final-state errors across diagnosed samples.
- Latency includes sampling and final model decoding, after warm-up and with CUDA
  synchronization. Loading, diagnostics, token-to-text conversion, and quality
  scoring are excluded. Mode order rotates between samples. These short-run
  timings are descriptive, not a hardware-independent speed claim.
- Final text is scored by the repository's unchanged GPT-2 Large perplexity and
  entropy implementation. All modes use the same sample seeds and metric setup.
- Sizes compare **single inference-state checkpoints**, not the original
  download containing both regular and EMA weights.

The output includes `summary.json`, `protocol.json`, full per-step diagnostics,
per-mode samples, and reloaded INT8 checkpoints. The protocol records layer names,
checkpoint provenance, exact schedules, hardware, and backend details. A 16-sample
experiment is exploratory; use a larger matched set before making quality claims.

The completed first-run table, per-step diagnostics and backend audit are in
[results/quantization_int8](../results/quantization_int8/).

The native INT8 Tensor Core comparison and validation are in
[results/quantization_native_int8](../results/quantization_native_int8/).
Native execution is confirmed, but did not beat simulated W8A8 or floating-point
latency in this first implementation.

Inference cost attribution and reproduction command are in
[results/inference_profile](../results/inference_profile/). The profiling script
measures ordinary latency before enabling annotations, then separates activation
quantization, integer GEMM, output scaling, padding, attention and normalization.
