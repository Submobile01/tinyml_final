# First inference run (Windows)

From `C:\Study\TinyML\final_project`:

```powershell
.\run-inference.ps1
# Optional: generate two samples with a different seed
.\run-inference.ps1 -Samples 2 -Seed 123
```

The launcher uses `.venv-inference`, which inherits CUDA PyTorch from the
existing `dno` conda environment. Keep that environment available. Additional
dependencies are installed locally in `.venv-inference`; the base environment
is not modified. The initial standalone `.venv` was unused after the large
PyTorch download was cancelled.

The script loads the official `embedded-language-flows/ELF-B-owt-torch`
checkpoint (EMA weights when present) and uses the upstream sampler and decoder.
Defaults: batch size 1, sequence length 1024, 32-step SDE, gamma 1.5,
self-conditioning guidance 3, seed 42, FP32 weights with BF16 autocast.
It generates unconditional text, so no prompt is required.

Results are written to `ELF/outputs/inference_smoke/samples.jsonl` and
`run.json`. Rerunning replaces these files. Hugging Face downloads are cached
in `.cache/huggingface` beside the repository. No dataset, training, W&B login,
or GPT-2 quality evaluator is required.

If a full checkpoint transfer stalls, download it in verified HTTP ranges first:

```powershell
.\.venv-inference\Scripts\python.exe ELF/scripts/download_checkpoint.py
```

The fallback populates the same Hugging Face cache and checks SHA-256 against
the checkpoint metadata before making the file available to inference.

The synchronized inference timer covers sampling and final model decoding,
excluding checkpoint loading and conversion of token IDs to text. The first
sample includes GPU cold-start overhead. Peak allocated memory is PyTorch's
live tensor allocation, not total device memory. This smoke run verifies
inference; it does not establish generation quality or benchmark performance.

To invoke the Python script directly from the project folder:

```powershell
.\.venv-inference\Scripts\python.exe ELF/scripts/infer_smoke.py --samples 1 --steps 32 --seed 42
```
