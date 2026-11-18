"""Generate N samples with a sampler and score them (Gen PPL with GPT-2 Large + entropy)."""
import json

import torch

from .common import RESULTS, Timer, gpu_mem, log
from .genppl import sample_entropy


def generate(sampler, n, steps, batch, seed, mode="fast", gamma=1.0, chunk=None):
    g = torch.Generator(device=sampler.device).manual_seed(seed)
    toks, times = [], []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for _ in range(n // batch):
        with Timer() as t:
            if mode == "fast":
                out = sampler.sample_fast(batch, steps, gamma=gamma, generator=g,
                                         chunk=chunk or max(16, 2048 // batch))
            else:
                out = sampler.sample_faithful(batch, steps, gamma=gamma, generator=g)
        times.append(t.seconds)
        toks.append(out.cpu())
    mem = gpu_mem()
    tokens = torch.cat(toks)
    steady = times[2:] if len(times) > 3 else times[-1:]     # first two batches = warm-up
    return tokens, dict(gen_seconds=round(sum(times), 2),
                        ms_per_sample=round(1000 * sum(steady) / (len(steady) * batch), 2),
                        peak_mem_gb=mem.get("peak_gb"))


def score(tokens, tok, ev):
    texts = tok.batch_decode(tokens)
    ppl, per = ev(texts)
    return texts, dict(gen_ppl=round(ppl, 3), entropy=round(sample_entropy(tokens), 4))


def run_eval(sampler, tok, ev, tag, steps, n=1024, batch=16, seed=1, mode="fast",
             save_tokens=True, extra=None, chunk=None):
    tokens, info = generate(sampler, n, steps, batch, seed, mode=mode, chunk=chunk)
    texts, metrics = score(tokens, tok, ev)
    res = dict(tag=tag, steps=steps, n=n, batch=batch, seed=seed, mode=mode, **metrics, **info)
    if extra:
        res.update(extra)
    sdir = RESULTS / "samples"
    sdir.mkdir(exist_ok=True)
    fname = "".join(c if c.isalnum() or c in "-_.+" else "_" for c in tag)   # no '/' or ':' in file names
    if save_tokens:
        torch.save(tokens.to(torch.int32), sdir / f"{fname}_s{steps}.pt")
        with open(sdir / f"{fname}_s{steps}_examples.txt", "w", encoding="utf-8") as f:
            for t in texts[:5]:
                f.write(t.replace("\n", " ") + "\n\n=====\n\n")
    with open(RESULTS / "evals.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    log(f"[{tag}] steps={steps} GenPPL={metrics['gen_ppl']:.2f} entropy={metrics['entropy']:.3f} "
        f"{info['ms_per_sample']:.1f} ms/sample peak={info['peak_mem_gb']}GB")
    return res
