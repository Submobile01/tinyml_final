"""Job 001: download the FMLM checkpoint, the GPT-2 tokenizer and the GPT-2 Large evaluator.

Everything goes into F:\\fmlm_quant\\.cache\\huggingface (HF_HOME is set by the runner).
Only the files we need are downloaded (no TF/Flax/ONNX copies of GPT-2 Large).
"""
import json
import os
import pathlib
import time

from huggingface_hub import snapshot_download

ROOT = pathlib.Path(os.environ["FQ_ROOT"])

REPOS = [
    ("david3684/FMLM-B-OWT", None),
    ("openai-community/gpt2", ["config.json", "tokenizer.json", "tokenizer_config.json",
                               "vocab.json", "merges.txt"]),
    ("openai-community/gpt2-large", ["config.json", "generation_config.json", "model.safetensors",
                                     "tokenizer.json", "tokenizer_config.json", "vocab.json",
                                     "merges.txt"]),
]

paths = {}
for repo, patterns in REPOS:
    t0 = time.time()
    for attempt in range(4):
        try:
            p = snapshot_download(repo_id=repo, allow_patterns=patterns)
            break
        except Exception as exc:  # network hiccups: retry
            print(f"download {repo} attempt {attempt} failed: {exc!r}", flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"failed to download {repo}")
    size = sum(f.stat().st_size for f in pathlib.Path(p).rglob("*") if f.is_file())
    print(f"{repo}: {p} ({size/2**20:.1f} MiB) in {time.time()-t0:.0f}s", flush=True)
    paths[repo] = p

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "paths.json").write_text(json.dumps(paths, indent=1), encoding="utf-8")
cfg = json.loads((pathlib.Path(paths["david3684/FMLM-B-OWT"]) / "config.json").read_text(encoding="utf-8"))
(ROOT / "results" / "fmlm_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print("top-level config keys:", list(cfg.keys()), flush=True)
print("DOWNLOAD_DONE", flush=True)
