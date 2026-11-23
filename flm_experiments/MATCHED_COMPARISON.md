# Matched FLM / FMLM quantization campaign

Current hardware plan (November 19): all stages now request L40S, including pending calibration 29643479, validation 29643480, primary 29643481, and common-step 29643482. The user prioritized starting sooner over matching earlier H200 runs. The completed L40S smoke test passed in 2m48s. Existing H200 references below describe the original plan; compare timings only within the actual GPU type recorded in each run manifest. Calibration memory fit is estimated from the code and still requires runtime verification. Job IDs and dependencies are unchanged.

This campaign reruns both official OpenWebText checkpoints under a shared quality-evaluation protocol. It is not an exact reproduction of the colleague's report: vocabulary and conditioning layers remain floating point, and no native low-bit kernels are used.

## Matrix

| Campaign | Models / steps | Recipes | Samples per configuration |
| --- | --- | --- | --- |
| Primary | FLM 32,128; FMLM 1,4 | All 10 below | 1024 |
| Common-step | Both models at 4,32 | Baseline, FP8, INT4 GPTQ, NVFP4 W4A4 GPTQ | 256 |

Ten recipes: floating baseline; INT8 W8A8; FP8 E4M3; INT4 W4A16 RTN and GPTQ; NVFP4-style W4A16 RTN and GPTQ; NVFP4-style W4A4 RTN and GPTQ; NVFP4-style W4A4 GPTQ with the 16 most sensitive modules kept FP8.

All runs use H200, batch size 4, 1024-token sequences, sample-specific CUDA seeds 1 onward, the original BF16 transformer computation and FP32 sampling state, upstream time schedules and final denoising, and GPT2-large FP32 evaluation with the existing upstream-compatible masking. FMLM uses gamma=0. Common-step seeds pair across models. Primary and common runs overlap in seeds; they are not independent replications.

## Quantization and calibration

The same 48 transformer linear modules are quantized in each model. INT4 uses signed symmetric [-7,7] groups of 128. NVFP4-style simulation uses E2M1 nearest-even values, one E4M3 scale per 16 contiguous input-axis elements, and an FP32 tensor scale; weights and activations use 1D groups. No random rotations or stochastic rounding. FP8 uses dynamic per-tensor E4M3 scaling; INT8 uses per-row weight and per-token activation scaling.

Each model gets 229,376 calibration tokens per module: 56 sequences at four trajectory times (0,.25,.5,.75), using seeds 50001 onward. FLM trajectories have 128 steps; FMLM trajectories have 4. Thus token budgets and conditioning times match, while each model's state distribution remains its own. Eight separate sequences (seeds 60001 onward) select damping .01/.05/.1 or RTN by held-out linear-output MSE. GPTQ labels therefore mean validation-selected GPTQ with an RTN fallback per module. Calibration uses unquantized trajectory inputs, fixed original group scales, and no activation ordering or sequential quantized-model feedback.

Two further sequences (seeds 70001 onward) rank single-module NVFP4 W4A4 perturbations by end-to-end output KL at the same four times. The mixed recipe protects the top 16 modules in FP8. This modest ranking budget is exploratory and is separate from final evaluation seeds.

GPTQ algorithm reference: [official GPTQ implementation](https://github.com/IST-DASLab/gptq/blob/main/gptq.py). Format reference: [NVIDIA NVFP4 documentation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html). This custom simulation is not a claim of NVIDIA kernel equivalence or deployment speedup.

## Execution and interpretation

The smoke correctness test (29643478) was subsequently switched in place to one L40S at the user's request. Calibration, calibrated-recipe validation, and primary/common comparisons still request H200. Smoke timing must therefore not be pooled with H200 comparison timing.

Scheduling adjustment on November 19: smoke job 29643478 and validation array 29643480 were reduced to a one-hour limit in place, preserving IDs and dependencies. Calibration and the main/common sweeps retain six-hour limits until new-format runtime measurements are available. Historical smoke tasks took 22–43 seconds each; historical 1024-sample FLM tasks took 6–21 minutes including evaluation. The new NVFP4 activation simulation and GPTQ calibration have not yet been timed.

Timing is recorded in `generation_timing.json`: per-invocation setup, CUDA-synchronized sampling wall time for each batch (including noise creation and CPU token transfer), text decoding/writing time, and sampling throughput. The first batch is retained and identifiable so warmup can be excluded in analysis. Resumed invocations retain separate timing sessions; throughput covers only measured samples. `process_timing.json` separately records generation and GPT2 evaluation subprocess wall times, including imports/model loading and excluding queue wait. Slurm accounting supplies overall job elapsed time. These are observed simulation costs, not native INT4/FP4/FP8 kernel speed benchmarks.

`submit_matched.py` submits numerical/real-model smoke tests, two calibration tasks, two calibrated-recipe validation tasks, then the primary and common arrays. Dependencies require successful completion. Each sweep array runs at most two tasks, for a combined maximum of four H200 GPUs. Job IDs are persisted immediately in `matched_jobs.json`; outputs are under `results/flm/matched-v1` and calibration artifacts under `.cache/matched-v1` on ORCD. Each task has a six-hour wall-time limit. A failed gate blocks its descendants.

Compare quantized-minus-baseline log perplexity and entropy within each model, then compare those changes across models at common steps. Raw perplexities at different step counts are useful quality/cost operating points but cannot isolate integration error. These results can establish whether calibrated four-bit formats narrow the gap; they cannot alone prove that integration error causes the remaining gap.

FLM checkpoint SHA256: `5715258cb3aac9cc8416607a3af5ca4ce0e86db1ca0e5b67ef038d837d95233d`.
FMLM checkpoint SHA256: `1c44219dc2f240556dd96e4631ec8465fea942dbc5eb85848b204eefc4dac48d`.
