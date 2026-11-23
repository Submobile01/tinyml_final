# FLM / FMLM quantization handover

Start here. This handover records the completed experiments and the next proposed
experiments; it does NOT claim that the proposed A1/B experiments are implemented.
The colleague's `fqab.tar.gz` was not available for inspection and is not included.

## Scientific objective and next work

Test whether few-evaluation FMLM preserves quality better under quantization than
many-evaluation FLM, and whether step-specific sensitivity and calibration mismatch
explain the difference. Treat fewer opportunities for error propagation as a
hypothesis, not an established explanation.

1. Review the colleague's fqab package (`fqab.tar.gz`) if supplied. Inspect its
   sampler, quantization scope, calibration budget, seeds and evaluator before use.
   Avoid duplicating its functionality. Its advertised runtime has not been verified.
2. Confirm quality on 1,024 samples: FLM 128 versus FMLM 4; reference, INT8,
   NVFP4 RTN, NVFP4 GPTQ, and mixed top16-FP8/GPTQ. FLM 512 is optional.
   Use full-vocabulary states for a consistent paired comparison; batch 4 and
   common per-sample random streams. Save tokens, per-sample entropy, NLL sums
   and scored-token counts; add token agreement to EACH MODEL'S own reference.
   Do not compute large-sample W2 for this confirmation.
3. A0: FMLM 1/2/4/8 evaluations, each with its own unquantized reference.
   Report absolute PPL, PPL ratio to reference, delta log-PPL, entropy and CIs.
4. A1: quantize only step k, and separately restore only step k to reference
   precision. Share all initial/subsequent noise. Include final denoising as a
   separate intervention. Do not sum these nonlinear effects as additive attribution.
5. A2: reuse paired_drift.py's local/propagated vector decomposition and cross term.
   Do not add squared norms while omitting the cross term.
6. B: compare original calibration against deployment-schedule calibration.
   Hold token-row budgets and quantization scope fixed; sample across timesteps
   rather than filling a calibration reservoir from early calls only. Seed the
   calibration RNG, particularly AWQ, and keep evaluation seeds separate.

Bootstrap generation batches together when activation scaling couples samples.
Compute bootstrap PPL as exp(sum NLL / sum valid token counts), not mean sample PPL.
The current evaluator returns per-sample mean NLL, so it needs an adapter exposing
the sums/counts for this purpose. Audit and document EOS/padding masking; do not
silently change the scoring convention when comparing to legacy results.

## Code map

| File under flm_experiments/ | Role |
|---|---|
| aligned_core.py | Current model loader, unchanged teammate quantizers, FLM Euler adapter, calibrated artifacts |
| vendor/teammate_38b91df/fq/ | Pinned teammate implementation; keep unchanged; provenance lists hashes |
| aligned_calibrate.py | Existing calibration; extend schedules/budgets/output namespaces for B |
| aligned_run.py / aligned_dispatch.py | Historical 1,024-sample quality/timing campaign, FMLM FAST by default |
| paired_drift.py / paired_dispatch.py | Full-state gamma-one diagnostics, local/propagated split, common noise |
| endpoint_w2.py | Current seeded quantization pattern; full-state endpoints, exact empirical OT, matched quality |
| compare_error_quality.py | Joins verified non-AWQ traces with W2 and quality |
| aligned_tests.py / test_paired_drift.py | Sampler/decomposition checks |
| run.py / schedule.py | Required upstream loader dependencies for aligned smoke; not the new campaign entry point |

The new 1,024-sample confirmation runner, per-step intervention runner,
schedule-matched calibration interface, and bootstrap evaluator are still to be
implemented or supplied by fqab. No new quantizer or model training is required.
Do not use the legacy `matched_*`, `overnight*`, or gamma-zero runs as the current baseline.

## Completed results and important qualifications

`results/comparison.md` and `results/comparison.json` contain 36 selected matched
rows: FLM 32/128/512, FMLM 4/32/128; 16 samples per configuration. PNGs are provided.
`results/quality_1024_summary.json` contains the earlier quality sweep (filter
group=primary, FLM=128, FMLM=4, samples=1024). It is NOT the same sampler/sample set
as the 16-sample diagnostics: historical FMLM uses the optimized embedding-space
sampler and batch 8; FLM uses full-state Euler and batch 4.

- Reference precision: FP32 weights/state, BF16 transformer, TF32 enabled; not all-FP32.
- Quantization is QDQ simulation, not native packed low-bit kernels. Timing does
  not establish deployment speedup from quantization.
- Scope includes body, vocabulary embedding and output. Mixed protects top16
  ranked body layers plus embedding/output in FP8, with GPTQ on remaining NVFP4 body.
- FMLM gamma=1. Its fast sampler can differ under activation-quantized embeddings;
  equal seeds in two embedding bases do not establish identical physical noise.
- FLM local error is time-weighted RMS velocity error on quantized states;
  FMLM local error is call-averaged RMS denoising flow-map error to target 1.
  Their magnitudes are not directly comparable across model families.
- W2 is exact assignment between 16 equal-weight empirical full-sequence vectors,
  not population W2 or token-space W2. Norms are divided by sqrt(d).
- Last model call is final denoising, not an Euler update. Pre-denoise endpoint
  times differ between step grids. More steps improving PPL while increasing
  discrepancy does not by itself show numerical integration error grows.
- AWQ's old random calibration-row selection was unseeded. endpoint_w2.py fixes
  the seed AFTER model loading inside fork_rng and stores weight hashes.
  Old AWQ local-error traces cannot be joined to these new weights. AWQ is omitted
  from the compact combined table for that reason.
- INT4 FMLM at many steps can collapse to repetitive text: low PPL alone is misleading.

## Recreate the environment and upstream source

Use Linux with an appropriate NVIDIA GPU. The experiments ran on ORCD L40S,
Python 3.11, torch 2.6.0+cu124, transformers 4.44.2. The requirements file supplies
other dependencies; it is not a full transitive environment lock.

```bash
python3.11 -m venv .venv-protocol311
source .venv-protocol311/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r flm_experiments/requirements-inference.txt matplotlib

git clone https://github.com/david3684/flm.git flm
git -C flm checkout 904468af4d5be949b488e79cfdcde1aa51b0d1cd
git -C flm apply ../handover/quantization/upstream-portability.patch

python flm_experiments/aligned_tests.py
python flm_experiments/endpoint_w2.py test
```

The patch makes flash_attn imports optional for the existing portable attention
path; it does not change upstream sampling math. Do not git-add the nested flm checkout.

## Checkpoints and calibration artifacts (transfer separately, never Git)

Expected checkpoint directories:

| Directory under .cache/models/ | Source | SHA256 of model.safetensors |
|---|---|---|
| flm-b-owt | david3684/FLM-B-OWT | 5715258cb3aac9cc8416607a3af5ca4ce0e86db1ca0e5b67ef038d837d95233d |
| fmlm-b-owt | david3684/FMLM-B-OWT | 1c44219dc2f240556dd96e4631ec8465fea942dbc5eb85848b204eefc4dac48d |
| gpt2-large | openai-community/gpt2-large | 5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce |

Transfer the complete directories with configs/tokenizers/download manifests from
the owner through authorized shared storage. Alternatively use download.py,
download_fmlm.py and download_evaluator.py and VERIFY the hashes above. The first
two resolve the upstream revision at download time, so they do not guarantee these
historical weights; a mismatch must be resolved, not silently accepted.

Existing calibrated artifacts live at:
`results/flm/teammate-aligned-v2/calibration/{flm,fmlm}/`
Each needs stats.pt, gptq.pt, ranking.json, COMPLETE.json (and gptq_report.json for
provenance). Transfer these as an artifact bundle WITH checksums; do not regenerate
silently when reproducing existing results. Some torch artifacts contain Python
objects and should be loaded only from trusted sources. If deliberately rebuilding,
run aligned_calibrate.py --kind flm / --kind fmlm on allocated GPUs, document this
as fresh calibration, and use a new results namespace.

For full local re-analysis, also transfer `results/flm/paired-drift-v1/` and
`results/flm/endpoint-w2-v2/` (JSON traces, costs, tokens and manifests), outside Git.
The compact handover snapshots alone are sufficient to inspect the findings.

## Cluster execution and artifact policy

Existing .sbatch files use the owner's ORCD advanced account/QoS. Replace account,
partition, GPU type and environment path for the colleague's allocation; do not
assume permission to charge another account. Run GPU work via Slurm, not login nodes.
The existing wrappers cd to SLURM_SUBMIT_DIR, so submit from the repository root.
Their HF_HUB_OFFLINE=1 assumes models have already been downloaded.

Existing campaign replay commands (NOT the new A/B experiments):
```bash
sbatch --time=00:15:00 flm_experiments/endpoint_w2.sbatch smoke
# Only after inspecting successful smoke results, and with required calibration:
sbatch --array=0-5%2 flm_experiments/endpoint_w2.sbatch array
```
These write endpoint-w2-v2 and skip completed grids. New experiments MUST use fresh
namespaces. Do not delete completion markers or overwrite old results to force reruns.

Save git commit, checkpoint/calibration hashes, quantization seed, sampling seeds,
batch, sampler, time schedule, quantization scope, GPU/software versions, Slurm IDs,
CUDA-synchronized timings, and peak memory with each experiment.

Never transfer personal SSH private keys, agent credentials, .env, .cache wholesale,
virtual environments, or private login configuration. Model caches are a separate
artifact transfer, not a reason to copy the .cache/orcd authentication directory.

## Git publishing checklist (owner)

`push-files.txt` is the explicit allowlist for this handover. It excludes unrelated
ELF changes, legacy campaigns, raw outputs, nested Git checkout and all credentials.
The file list and snapshots were prepared locally; nothing was staged or pushed.

On a dedicated branch, inspect pre-existing staged changes first, then in PowerShell:
```powershell
git switch -c handover/flm-fmlm-quantization
git diff --cached --name-only
Get-Content handover/quantization/push-files.txt | ForEach-Object { git add -- $_ }
git diff --cached --stat
git diff --cached --check
```
Review every staged file before committing. If unrelated files were already staged,
exclude them from this handover commit without discarding the work. Commit and push
only after review, then give the colleague the branch AND exact commit SHA.

Send this prompt with the branch:
> Read handover/quantization/HANDOVER.md first. Audit the supplied fqab package
> against the documented full-state protocol. Reuse existing quantizers and A2
> diagnostics. Implement only missing 1,024-sample confirmation, A1 interventions,
> schedule-matched calibration and uncertainty estimates. Keep old artifacts intact;
> validate reference controls, shared-noise pairing and seeded AWQ before submitting
> the full sweep. Treat the fewer-steps explanation as a hypothesis.
