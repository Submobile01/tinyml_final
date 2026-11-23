"""Shared helpers for the job scripts."""
import json
import os
import pathlib
import time

import torch

ROOT = pathlib.Path(os.environ.get("FQ_ROOT", pathlib.Path(__file__).resolve().parents[1]))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def paths():
    return json.loads((RESULTS / "paths.json").read_text(encoding="utf-8"))


def setup_torch():
    torch.backends.cuda.matmul.allow_tf32 = True      # as in the official FMLM eval
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(False)


def load_all(device="cuda"):
    from .genppl import fmlm_tokenizer
    from .model import load_fmlm
    p = paths()
    model = load_fmlm(p["david3684/FMLM-B-OWT"], device=device)
    tok = fmlm_tokenizer(p["openai-community/gpt2"])
    assert len(tok) == model.vocab_size, (len(tok), model.vocab_size)
    return model, tok, p


def save_json(name, obj):
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    return path


def load_json(name, default=None):
    path = RESULTS / name
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


class Timer:
    def __init__(self, sync=True):
        self.sync = sync

    def __enter__(self):
        if self.sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


def gpu_mem():
    if not torch.cuda.is_available():
        return {}
    return dict(alloc_gb=round(torch.cuda.memory_allocated() / 2**30, 3),
                peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3))
