# ELF-B OpenWebText reproduction

The completed 1,000-sample ELF-B run achieved generative perplexity **24.5387**
and unigram entropy **5.1615**, closely matching the official PyTorch README's
32-step SDE reference of **24.1 / 5.15**. See the saved
[baseline artifacts](../results/baseline/) and the [project quickstart](../README.md).

Source: https://github.com/lillian039/ELF/tree/pytorch_elf
Local upstream commit: `b29d8833609e9ab7f67cd9da39435ac5cea04837`.

## Installed setup

Use `.venv-inference` from the parent project folder. It inherits GPU PyTorch
from the existing `dno` environment. `requirements-evaluation.txt` records the
additional dependencies; `evaluation-environment.json` records actual versions.
SciPy 1.13.1 is installed locally to match NumPy 1.26.4; `dno` is unchanged.

The GPT-2 Large evaluator is saved at `.cache/models/gpt2-large` in the parent
project folder, pinned to revision `32b71b12589c2f8d625668d2335a01cac3249519`
of `openai-community/gpt2-large`. The download script verifies the weights'
SHA-256 and supports resuming interrupted downloads.

## Commands (from the parent project folder)

```powershell
# Score existing smoke samples using the repository's evaluator.
.\run-evaluation.ps1

# Generate 1,000 fresh ELF-B samples, then score them.
.\run-reproduction.ps1

# A short end-to-end check, saved in its own output folder.
.\run-reproduction.ps1 -Samples 5

# Optional 64-step ELF-B ablation; this is not the README's 32-step target.
.\run-reproduction.ps1 -Steps 64

# Score another completed generation run.
.\run-evaluation.ps1 -InputFile ELF/outputs/elf_b_owt_32steps_seed42_20261111_141530_951/samples.jsonl
```

The reproduction launcher creates a timestamped folder containing `samples.jsonl`,
`run.json`, and `ppl_metrics.jsonl`. Scoring appends to the metrics file. Generation
and evaluation run in separate processes so their models do not share GPU memory.
Generation writes each completed batch to `samples.jsonl.partial`, then renames
it on success. An interrupted run is not a completed benchmark; rerunning starts
from the seed again rather than resuming from the partial file.

The completed baseline is saved locally under
`outputs/elf_b_owt_32steps_seed42_20261111_141530_951`. Its configuration and
metrics are also preserved in the tracked `results/baseline/` folder at the
project root.

## Protocol and limits

- Pretrained ELF-B OWT checkpoint `checkpoint_95085`, EMA weights.
- 1,000 unconditional samples, sequence length 1,024, seed 42.
- 32-step SDE, logit-normal schedule, gamma 1.5, SC-CFG 3, CFG 1.
- FP32 weights with BF16 autocast; no integer quantization.
- Upstream sampling and decoding functions, with RNG reset after model loading.
- Upstream `scripts/eval_ppl.py` and `utils/metrics_utils.py` score with GPT-2 Large,
  BF16, context length 1,024. The metric implementation is unchanged.
- Batch size 4 for generation and 1 for scoring, single RTX 3070 Ti Laptop GPU,
  no torch.compile. These differ from the authors' multi-device setup. Random
  draws and numerical results need not match their runs exactly.
- The evaluator retokenizes with GPT-2 and truncates each sample to 1,024 GPT-2
  tokens. Its entropy is mean per-sample unigram entropy in natural-log units.
- Lower perplexity alone does not establish better quality; monitor entropy and
  repetition too. Report discrepancies rather than tuning to one desired score.

No training data is required for this unconditional evaluation. Reproducing
translation, summarization, ELF-M, or ELF-L requires separate checkpoints and,
for conditional tasks, the corresponding evaluation datasets. They are not
included in this first ELF-B setup.

## Setup validation

The existing five smoke samples (seed 123, generation batch size 1) were scored
successfully: generative perplexity **20.2589**, mean entropy **5.0836**.
See `outputs/inference_smoke/ppl_metrics.jsonl` for the saved record. Five samples
are not a reproduction of the paper's result, and lower perplexity alone does
not imply better generation quality.

The complete `run-reproduction.ps1 -Samples 5` launcher also passed, using seed
42 and generation batch size 4: perplexity **28.0206**, entropy **5.2574**.
Artifacts: `outputs/elf_b_owt_32steps_seed42_20261111_124538_587`.
The difference between the two short checks reinforces the need for a larger
sample set before drawing conclusions.
