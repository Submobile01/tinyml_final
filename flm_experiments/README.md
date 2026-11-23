# FLM baseline and quantization experiments

This experiment uses **undistilled FLM-B-OWT**, not FMLM or ELF. The model is
`david3684/FLM-B-OWT`, revision `624471b934fdd0421757d62290f7e639f32566d3`.
The downloaded safetensors SHA-256 is
`5715258cb3aac9cc8416607a3af5ca4ce0e86db1ca0e5b67ef038d837d95233d`.
Upstream code: `flm/`, commit `904468af4d5be949b488e79cfdcde1aa51b0d1cd`.

## Protocol

- 1,024-token sequences; local pilot batch size 1, ORCD default batch size 4;
  seed 1 + sample ID, so every method and
  step count uses the same initial noise for each sample. This differs from the
  upstream batched RNG stream, so published results are statistical references.
  Compare methods at the same batch size: dynamic per-tensor FP8 activation
  scales and floating-point matrix multiplication can depend on batch size.
- Upstream Euler update, uniform grid in conditioning time tau, the upstream
  lookup-table transform to physical time, epsilon 1e-5, and final denoising.
- FP32 weights and state; BF16 autocast within the transformer, matching upstream.
- The upstream custom attention path preserves attention softcap 50 and rotary
  embeddings without requiring FlashAttention on Windows. Output softcap is 30.
- Strict checkpoint loading. The Hugging Face artifact is used as published;
  it does not contain a separate EMA container to select at inference time.
- GPT-2 Large **FP32** evaluation, decode/re-tokenize to 1,024 tokens and upstream
  EOS masking; entropy is computed on original generated token IDs in nats.
  Evaluator revision and checksum are in `evaluator_identity.json`.
- Run generation and evaluation separately so both models need not occupy VRAM.
- Every run saves configuration, weights checksum, GPU, sample tokens/text,
  per-sample likelihood totals and entropy. Timings include startup overhead.

## Initial methods

All initial quantization experiments target the 48 transformer linear modules:
QKV, attention output, MLP up, and MLP down in each of 12 blocks. Vocabulary
embedding/head, normalization, time embedding and modulation remain floating point.

| Method | Weights | Activations |
|---|---|---|
| `none` | Original FP32 | Upstream BF16 transformer compute |
| `w8a16` | Symmetric per-output-channel INT8 RTN | BF16 compute |
| `w8a8` | Same INT8 | Dynamic symmetric per-token INT8 QDQ |
| `w4a16` | Symmetric INT4 RTN, groups of 128 input channels | BF16 compute |
| `fp8` | E4M3FN, per-tensor absmax scaling | Dynamic per-tensor E4M3FN QDQ |

These are **simulated quantization quality experiments**: rounded weights remain
in floating-point tensors. They do not demonstrate packed-model compression or
native integer/FP8/FP4 acceleration. INT4 is not NVFP4. No GPTQ, AWQ or
SmoothQuant results are claimed by these scripts.

`sensitivity.py` ranks single-layer INT4 perturbations by normalized output KL
on five time points of a held-out trajectory (seed 10001). Pass selected names
to `run.py --method w4a16 --keep ...` to keep those modules at INT8. This is a
small calibration pilot; validate on more trajectories before treating the
ranking as stable.

## Run locally

From the project root, use `.venv-inference/Scripts/python.exe` on Windows.

```powershell
python flm_experiments/download.py
python flm_experiments/download_evaluator.py
python flm_experiments/test_protocol.py
python flm_experiments/sweep.py --samples 16 --steps 32 128
python flm_experiments/summarize.py results/flm/pilot
python flm_experiments/sensitivity.py --output results/flm/sensitivity.json
python flm_experiments/diagnose.py --method w4a16 --steps 128 --output results/flm/drift_w4_128.json
```

`run.py --resume` resumes complete JSONL records with matching configuration.
A truncated final JSONL line is rejected, rather than silently discarded.
Use a different output directory when changing settings.

## Integration-error study

`diagnose.py` runs floating-point and quantized trajectories from identical noise.
At each step it measures quantized-vs-reference model outputs on a **shared
reference state**, local velocity error, and the error after the quantized path
has evolved independently. These separate local perturbation from accumulated
trajectory drift. The `none` method is a zero-error control.

Neither a larger PPL gap at more steps nor same-step trajectory drift alone
isolates discretization error. A subsequent convergence experiment should compare
floating-point and quantized trajectories at matched physical times against a
step-refined reference, and check that the reference itself has converged.
Keep state arithmetic precision fixed while varying network precision. Do not
interpret a 512- or 1,024-step run as an exact ODE solution without that check.

## ORCD

`orcd.sbatch` uses the user-supplied advanced GPU partition/account/QoS. It creates
eight tasks: baseline, W8A8, W4A16 and FP8 at 32 and 128 steps, 1,024 samples each, with
at most two simultaneous GPUs. Submit from the staged project root. Override
`FLM_PYTHON` to select the isolated environment; use an H100 constraint when the
chosen PyTorch build does not support Blackwell. Each task can be resumed with
the same output directory after a timeout.

Local keys are in ignored `.cache/orcd/`; never upload or commit a private key.
The project key requires a recent ORCD OnDemand login. Only public model weights
and these experiment scripts are staged on the cluster.

Submitted job IDs and the exact remote directory are recorded in
`results/flm/orcd/jobs.json`. From Windows, run
`./flm_experiments/status-orcd.ps1` to check Slurm, or add `-Collect` to copy
available results back. A submitted/dependency-pending job is not a completed
experiment; inspect Slurm exit status and each run's `metrics.json`.

## Interpreting results

### Additional overnight campaigns

Submitted on November 18, 2026, using the advanced account and L40S GPUs:

| Job | Campaign | Design |
|---|---|---|
| 29604221 | Fresh-seed replication | 128 samples per configuration, seeds 20001–20128; baseline, W8A8, W4A16, FP8 at 32/128 steps |
| 29604222 | Longer integration | 128 paired samples each; baseline, W8A8, W4A16 at 512 steps |
| 29604223 | Sensitivity-based mixed precision | 256 paired samples each at 32/128 steps; baseline, pure INT4, and INT4 with top 4/8/16 modules protected at INT8 |

All use batch size 4, the existing inference runner, and FP32 GPT-2 scoring.
The three jobs are chained to use at most one additional GPU. Mixed precision
also requires successful completion of diagnostics job 29603035; its actual
48-module ranking was validated before leaving the jobs queued. Each campaign
saves its plan, samples, metrics, and summary under `results/flm/overnight-*`
on ORCD. Each job has a four-hour walltime limit and outputs can be resumed.
These are simulated quantization studies, including the mixed-precision run.

### Initial pilots

The initial 16-sample runs are **pilots**, not a completed 1,024-sample reproduction.
See `results/flm/pilot/summary.json` and `paired_summary.json` for measured results.
The latter uses paired sample bootstrap intervals; these do not estimate
across-seed or across-hardware uncertainty. Compare PPL and entropy together.
Published upstream references are 240.11 / 5.72 at 32 steps and 103.30 / 5.58
at 128 steps (Gen PPL / entropy). These are reference values, not measurements
from this project.
