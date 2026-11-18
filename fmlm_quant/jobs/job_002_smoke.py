"""Job 002: smoke test - load FMLM, generate a few samples with both samplers, quick Gen PPL,
and probe which low-precision GEMM kernels work on this GPU."""
import torch

from fq.common import Timer, gpu_mem, load_all, log, save_json, setup_torch
from fq.genppl import GenPPL, sample_entropy
from fq.kernels import gemm_bench, probe
from fq.sampler import FMLMSampler

setup_torch()
out = {}
log("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
out["kernels"] = probe()
log("kernel probe:", out["kernels"])

model, tok, P = load_all()
n_params = sum(p.numel() for p in model.parameters())
log(f"FMLM loaded: {n_params/1e6:.2f}M params, vocab={model.vocab_size}")
out["n_params"] = n_params
out["param_breakdown"] = {
    "vocab_embed": model.vocab_embed.embedding.numel(),
    "output_linear": model.output_layer.linear.weight.numel() + model.output_layer.linear.bias.numel(),
    "blocks": sum(p.numel() for p in model.blocks.parameters()),
}
sampler = FMLMSampler(model)
texts = {}
for steps in (1, 4):
    g = torch.Generator(device="cuda").manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t:
        tf = sampler.sample_faithful(4, steps, gamma=1.0, generator=g)
    mem_f = gpu_mem()
    g = torch.Generator(device="cuda").manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t2:
        ts = sampler.sample_fast(4, steps, gamma=1.0, generator=g)
    mem_s = gpu_mem()
    out[f"steps{steps}"] = dict(faithful_s=t.seconds, fast_s=t2.seconds, faithful_mem=mem_f,
                                fast_mem=mem_s, ent_faithful=sample_entropy(tf),
                                ent_fast=sample_entropy(ts))
    texts[f"faithful_{steps}"] = tok.batch_decode(tf)
    texts[f"fast_{steps}"] = tok.batch_decode(ts)
    log(f"steps={steps}: faithful {t.seconds:.2f}s {mem_f}, fast {t2.seconds:.2f}s {mem_s}")
    log("faithful sample:", texts[f"faithful_{steps}"][0][:400].replace("\n", " "))
    log("fast sample:", texts[f"fast_{steps}"][0][:400].replace("\n", " "))

ev = GenPPL(P["openai-community/gpt2-large"])
for k, v in texts.items():
    ppl, _ = ev(v)
    out[f"genppl_{k}"] = ppl
    log(f"quick Gen PPL ({k}, 4 samples): {ppl:.2f}")
del ev
torch.cuda.empty_cache()
out["gemm_bench"] = gemm_bench()
log("gemm bench:", out["gemm_bench"])
save_json("smoke.json", out)
save_json("smoke_texts.json", texts)
log("SMOKE_DONE")
