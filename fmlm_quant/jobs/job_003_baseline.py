"""Job 003: reproduce the paper's FMLM (OWT) numbers with the faithful sampler, and check that
the memory-efficient sampler matches them. 1024 samples per setting, GPT-2 Large judge."""
import torch

from fq.common import load_all, log, save_json, setup_torch
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.sampler import FMLMSampler

setup_torch()
model, tok, P = load_all()
sampler = FMLMSampler(model)
ev = GenPPL(P["openai-community/gpt2-large"])
paper = {1: 168.30, 2: 133.29, 4: 111.31, 8: 86.50, 16: 63.63, 32: 45.09}
rows = []
for steps in (1, 2, 4, 8):
    r = run_eval(sampler, tok, ev, "bf16_faithful", steps, n=1024, batch=16, seed=1, mode="faithful",
                 extra=dict(paper=paper[steps]))
    rows.append(r)
for steps in (1, 2, 4, 8, 16):
    r = run_eval(sampler, tok, ev, "bf16_fast", steps, n=1024, batch=32, seed=1, mode="fast",
                 extra=dict(paper=paper[steps]))
    rows.append(r)
save_json("baseline.json", rows)
log("BASELINE_DONE")
