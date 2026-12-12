"""Section 5 GPU worker. Run benchmark.py to collect the poster measurements.

Both models use FlexAttention, torch.compile and a fused vocabulary update.
The Blackwell run loads the folded GPTQ weights and uses real NVFP4 GEMMs.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fq.common import Timer, load_all, paths, setup_torch
from fq.deploy import deploy, weight_bytes
from fq.model import set_attn_backend
from fq.nvfp4 import set_compiled_quant
from fq.sampler import FMLMSampler

BATCH = 32
STEPS = {"flm-bf16": 128, "fmlm-bf16": 4, "fmlm-nvfp4-cs": 4}


class FLMFastSampler(FMLMSampler):
    """FLM's Euler sampler in embedding space. With x = z @ E the update becomes
    x <- (1 - a) x + a (p @ E), a = dt / (1 - t + 1e-5), the same form as the FMLM vocab step with
    no noise, and x_0 = z_0 @ E ~ N(0, E^T E) is drawn as eta @ C (FMLMSampler.noise_embed).
    The last step returns argmax p. Same distribution as v2_flm.FLMSampler, no (B, L, V) tensor."""

    @torch.no_grad()
    def sample_fast(self, B, steps, gamma=None, generator=None, chunk=128, record=None):
        model = self.model
        x = self.noise_embed(B, generator)
        tau = torch.linspace(0, 1, steps + 1, device=self.device)
        times = self.tm.tau_to_t(tau)
        tokens = torch.empty((B, self.L), dtype=torch.long, device=self.device)
        zero = torch.zeros((B, 1, 1), device=self.device)
        vupd, amax = self._fused_fns()
        for i in range(steps):
            h = model.trunk(x, model.cond(tau[i].expand(B)))
            if i == steps - 1:
                for s0 in range(0, self.L, chunk):
                    tokens[:, s0:s0 + chunk] = amax(h[:, s0:s0 + chunk].contiguous())
                break
            a = ((times[i + 1] - times[i]) / (1 - times[i] + 1e-5)).expand(B).reshape(B, 1, 1)
            w_z, w_D = 1.0 - a, a
            x_next = torch.empty_like(x)
            for s0 in range(0, self.L, chunk):
                xc = x[:, s0:s0 + chunk].contiguous()
                x_next[:, s0:s0 + chunk] = vupd(h[:, s0:s0 + chunk].contiguous(), xc, xc,
                                                w_z, w_D, zero)      # noise term: 0 * xc
            x = x_next
        return tokens


def build(config):
    """Load a fresh CPU checkpoint and deploy its weights before timing."""
    is_flm = config == "flm-bf16"
    is_fp4 = config == "fmlm-nvfp4-cs"
    if is_flm:
        from v2_flm import load_flm

        base, tokenizer, _ = load_flm(device="cpu", root=os.environ.get("FLM_ROOT"))
    else:
        base, tokenizer, _ = load_all(device="cpu")

    given = None
    if is_fp4:
        from fq.fold import add_bias, fold
        from fq.quant import get_module
        from v2_run import load_given_w

        given, spec = load_given_w("DC+AWQ3+SYM")
        fold(base, spec["shift"], spec["smooth"])
        for name, delta in spec["bias"].items():
            add_bias(get_module(base, name), delta)

    set_compiled_quant(is_fp4)
    torch._dynamo.reset()
    kind = "nvfp4t" if is_fp4 else "bf16"
    model = deploy(base, kind, given_w=given)
    model = model.to("cuda").eval()
    torch.cuda.synchronize()
    # Count parameters and buffers before compilation or creation of rotary caches.
    row = dict(config=config, steps=STEPS[config], batch=BATCH,
               weight_mib=round(weight_bytes(model) / 2**20, 1),
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda)
    model.trunk = torch.compile(model.trunk, dynamic=False)
    model.head = torch.compile(model.head, dynamic=False)
    sampler_cls = FLMFastSampler if is_flm else FMLMSampler
    return sampler_cls(model, fused=True), tokenizer, row


def time_one(sampler, steps):
    """Compile once, warm up twice, then use the median of three synchronized calls."""
    generator = torch.Generator(device="cuda").manual_seed(0)

    def sample():
        sampler.sample_fast(BATCH, steps, generator=generator, chunk=2048 // BATCH)

    for _ in range(3):
        sample()
    times = []
    for _ in range(3):
        with Timer() as timer:
            sample()
        times.append(timer.seconds)
    return round(statistics.median(times) * 1000 / BATCH, 3)


def measure(config, evaluator):
    sampler, tokenizer, row = build(config)
    if evaluator is None:
        row["ms_per_sample"] = time_one(sampler, row["steps"])
    else:
        from fq.evaluate import generate, score

        tokens, _ = generate(sampler, 1024, row["steps"], BATCH, seed=1, mode="fast")
        _, metrics = score(tokens, tokenizer, evaluator)
        row.update(kind="genppl", n=1024, seed=1, gen_ppl=metrics["gen_ppl"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("configs", choices=STEPS, nargs="+")
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for sampling.")
    if "fmlm-nvfp4-cs" in args.configs:
        if torch.cuda.get_device_capability()[0] < 10 or not hasattr(torch, "float4_e2m1fn_x2"):
            parser.error("Real NVFP4 requires a Blackwell GPU and an FP4-capable PyTorch build.")

    setup_torch()
    set_attn_backend("flex")
    evaluator = None
    if args.quality:
        from fq.genppl import GenPPL

        evaluator = GenPPL(paths()["openai-community/gpt2-large"])
    rows = []
    for config in args.configs:
        gc.collect()
        torch.cuda.empty_cache()
        row = measure(config, evaluator)
        print(row, flush=True)
        rows.append(row)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
