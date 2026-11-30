"""Trajectory analysis of the quantised FLM / FMLM with the tools of the flow-model
quantisation literature.

1. Trajectory error (Varam et al., "Low-bit, high-fidelity: optimal transport quantization for
   flow matching", arXiv 2511.11418). With the same noise, e_k = x^q_k - x_k is the deviation
   of the quantised trajectory from the full-precision one. Their bound
   d|e|/dt <= L_x |e| + eps says that the error injected at every step (eps: the error of the
   quantised network on the same state) accumulates, and that the network's response to the
   deviated state (L_x) amplifies it. Both are measured, in embedding space (the network input):
     inj_k   injected error of step k: (p_q(x_k) - p(x_k)) E, on the full-precision state
     dev_k   the actual deviation e_k at the input of step k
     lin_k   what the injected errors alone add up to when they are carried forward by the
             sampler's own linear update (no network response): the deviation if L_x were 0
     amp_k = |dev_k| / |lin_k|  (> 1: the network amplifies a deviation, < 1: it damps it)
2. Systematic and random part. The mean of inj_k over all tokens (a vector in embedding space)
   is the part of the error every token shares; `inj_bias_share` is its share of the energy,
   and `cos_*` say how well these mean vectors of different steps are aligned. The mean
   correction of the +BC variants targets this part.
3. Time dependence, as in the timestep-aware PTQ work on diffusion / flow transformers (HTG,
   arXiv 2503.06930; AdaTSQ, arXiv 2602.09883): the per-step profile of the injected error
   (`kl`), and with --probe how much of the constant part of the foldable layers' inputs
   moves with the sampling time (a static shift cannot remove the part that moves).

Everything is measured with the vocab embedding left in BF16, so that both trajectories live
in the same embedding space and the body / head method is isolated.

  python jobs_v2/v2_traj.py fmlm --steps 4 8 16 --n 64 --batch 16
  python jobs_v2/v2_traj.py flm  --steps 128 --n 16 --batch 2
  python jobs_v2/v2_traj.py flm  --probe
Set FQ_ROOT as for v2_run.py / v2_flm.py. Writes results_v2[_flm]/traj_s<steps>.json and
traj_probe.json.
"""
import argparse
import json
import math
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import v2_run as V                                               # noqa: E402
from fq.common import log, setup_torch                           # noqa: E402
from fq.gptq_aa import record_states                             # noqa: E402
from fq.quant import block_linear_names, get_module              # noqa: E402
from fq.sampler import process_output                            # noqa: E402

DEFAULT = ["GPTQ-orig", "GPTQ-orig+BC", "DC+AWQ3+SYM", "DC+AWQ3+SYM+BC"]


def _kl(p, q):
    """KL(p || q) of two (unnormalised) sums of probability vectors."""
    p, q = p / p.sum(), q / q.sum()
    return (p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum().item()


class Acc:
    """Sums over the tokens of one sampling step."""

    def __init__(self, d, vocab, device):
        self.n = self.dis_loc = self.dis_traj = 0
        self.kl = self.inj_sq = self.dev_sq = self.ref_sq = self.lin_sq = 0.0
        z = lambda k: torch.zeros(k, dtype=torch.float64, device=device)  # noqa: E731
        self.inj_sum, self.dev_sum = z(d), z(d)
        # sums of the predicted distributions over tokens: reference (two halves of the batches,
        # for a noise floor), quantised net on the reference state, quantised trajectory
        self.marg = dict(r0=z(vocab), r1=z(vocab), l=z(vocab), q=z(vocab))

    def add(self, kl, dis_loc, dis_traj, inj, dev, ref, lin, marg, half):
        self.n += inj.shape[0] * inj.shape[1]
        self.kl += kl
        self.dis_loc += dis_loc
        self.dis_traj += dis_traj
        self.inj_sq += inj.double().pow(2).sum().item()
        self.dev_sq += dev.double().pow(2).sum().item()
        self.ref_sq += ref.double().pow(2).sum().item()
        self.lin_sq += lin.double().pow(2).sum().item()
        self.inj_sum += inj.double().sum((0, 1))
        self.dev_sum += dev.double().sum((0, 1))
        self.marg[f"r{half}"] += marg[0]
        self.marg["l"] += marg[1]
        self.marg["q"] += marg[2]

    def row(self):
        n = self.n
        im, dm = self.inj_sum / n, self.dev_sum / n
        mr = self.marg["r0"] + self.marg["r1"]
        r = lambda x: round(x, 6)  # noqa: E731
        return dict(kl=r(self.kl / n), disagree_local=r(self.dis_loc / n), disagree_traj=r(self.dis_traj / n),
                    # shift of the token-averaged prediction: what every token shares
                    marg_local=round(_kl(mr, self.marg["l"]), 7), marg_traj=round(_kl(mr, self.marg["q"]), 7),
                    marg_floor=round(_kl(self.marg["r0"], self.marg["r1"]), 7),
                    inj_rms=r(math.sqrt(self.inj_sq / n)),
                    inj_bias_share=r(im.pow(2).sum().item() / max(self.inj_sq / n, 1e-30)),
                    dev_rms=r(math.sqrt(self.dev_sq / n)), ref_rms=r(math.sqrt(self.ref_sq / n)),
                    lin_rms=r(math.sqrt(self.lin_sq / n)),
                    dev_bias_share=None if self.dev_sq == 0 else r(dm.pow(2).sum().item() / (self.dev_sq / n)),
                    amp=None if self.lin_sq == 0 else r(math.sqrt(self.dev_sq / self.lin_sq))), im


@torch.no_grad()
def run_fmlm(model, q, sampler, steps, B, g, acc, half, chunk=128):
    """One batch of paired FMLM trajectories (fast sampler, gamma = 1)."""
    x_r = sampler.noise_embed(B, g)
    x_q, lin = x_r.clone(), torch.zeros_like(x_r)
    for i, s in enumerate(sampler.schedule(steps, B, 1.0)):
        h_r = model.trunk(x_r, model.cond(s["tau_curr"], s["tau_tilde"]))
        h_l = q.trunk(x_r, q.cond(s["tau_curr"], s["tau_tilde"]))
        h_q = q.trunk(x_q, q.cond(s["tau_curr"], s["tau_tilde"]))
        de = [torch.empty_like(x_r) for _ in range(3)]            # D @ E of ref, local, trajectory
        marg = [torch.zeros(sampler.V, dtype=torch.float64, device=sampler.device) for _ in range(3)]
        kl = dis_loc = dis_traj = 0
        for s0 in range(0, sampler.L, chunk):
            sl = slice(s0, s0 + chunk)
            lp = [process_output(m.head(h[:, sl]).float()) for m, h in ((model, h_r), (q, h_l), (q, h_q))]
            kl += (lp[0].exp() * (lp[0] - lp[1])).sum().item()
            top = [x.argmax(-1) for x in lp]
            dis_loc += (top[0] != top[1]).sum().item()
            dis_traj += (top[0] != top[2]).sum().item()
            for k in range(3):
                p = lp[k].exp()
                marg[k] += p.sum((0, 1), dtype=torch.float64)
                de[k][:, sl] = model.vocab_embed(p).float()
            del lp, p
        inj = de[1] - de[0]
        acc[i].add(kl, dis_loc, dis_traj, inj, x_q - x_r, x_r, lin, marg, half)
        if i == steps - 1:
            break
        t_curr, t_tilde = s["t_curr"].view(-1, 1, 1), s["t_tilde"].view(-1, 1, 1)
        w_z = (1.0 - t_tilde) / (1.0 - t_curr)                   # as FMLMSampler.sample_fast
        w_D = (t_tilde - t_curr) / (1.0 - t_curr) + (s["sigma_tilde"] - s["sigma_target"]).view(-1, 1, 1)
        noise = s["sigma_target"].view(-1, 1, 1) * sampler.noise_embed(B, g)
        x_r, x_q = w_z * x_r + w_D * de[0] + noise, w_z * x_q + w_D * de[2] + noise
        lin = w_z * lin + w_D * inj


@torch.no_grad()
def run_flm(model, q, sampler, steps, B, g, acc, half):
    """One batch of paired FLM trajectories (full-state Euler sampler of jobs_v2/v2_flm.py)."""
    E = model.vocab_embed.embedding.float()
    emb = lambda t: torch.einsum("blv,ve->ble", t, E)  # noqa: E731
    z_r = torch.randn((B, sampler.L, sampler.V), device=sampler.device, dtype=torch.float32, generator=g)
    z_q = z_r.clone()
    lin = torch.zeros((B, sampler.L, E.shape[1]), device=sampler.device)
    tau = torch.linspace(0, 1, steps + 1, device=sampler.device)
    times = sampler.tm.tau_to_t(tau)
    for i in range(steps):
        cur = tau[i].expand(B)
        lp_r = process_output(model(z_r, cur).float())
        lp_l = process_output(q(z_r, cur).float())
        kl = (lp_r.exp() * (lp_r - lp_l)).sum().item()
        p_r, p_l = lp_r.exp_(), lp_l.exp_()
        top_r = p_r.argmax(-1)
        dis_loc = (top_r != p_l.argmax(-1)).sum().item()
        marg = [p_r.sum((0, 1), dtype=torch.float64), p_l.sum((0, 1), dtype=torch.float64)]
        inj = emb(p_l.sub_(p_r))
        del p_l, lp_l
        p_q = process_output(q(z_q, cur).float()).exp_()
        dis_traj = (top_r != p_q.argmax(-1)).sum().item()
        marg.append(p_q.sum((0, 1), dtype=torch.float64))
        acc[i].add(kl, dis_loc, dis_traj, inj, emb(z_q - z_r), emb(z_r), lin, marg, half)
        if i == steps - 1:
            break
        a = ((times[i + 1] - times[i]) / (1 - times[i] + 1e-5)).item()
        z_r.add_(p_r.sub_(z_r), alpha=a)                          # z + a (p - z)
        z_q.add_(p_q.sub_(z_q), alpha=a)
        lin = (1 - a) * lin + a * inj
        del p_r, p_q, lp_r


def analyse(kind, model, steps, n, batch, variants):
    sampler = V.Sampler(model)
    d = model.vocab_embed.embedding.shape[1]
    tau = torch.linspace(0, 1, steps + 1)[:-1].tolist()
    out = dict(model=kind, steps=steps, trajectories=n, batch=batch, embed="bf16", variants={})
    for v in variants:
        q = V.sampler_for(model, v)[1]
        acc = [Acc(d, sampler.V, sampler.device) for _ in range(steps)]
        g = torch.Generator(device=sampler.device).manual_seed(20261129)
        for b in range(n // batch):
            (run_flm if kind == "flm" else run_fmlm)(model, q, sampler, steps, batch, g, acc, b % 2)
        rows, means = [], []
        for t, a in zip(tau, acc):
            row, im = a.row()
            rows.append(dict(tau=round(t, 5), **row))
            means.append(im)
        M = torch.nn.functional.normalize(torch.stack(means), dim=1)
        C = M @ M.T                                               # cosines of the mean injected errors
        k = len(means)
        res = dict(rows=rows, kl_sum=round(sum(r["kl"] for r in rows), 5),
                   marg_local_sum=round(sum(r["marg_local"] for r in rows), 6),
                   cos_adjacent=None if k < 2 else round(torch.diagonal(C, 1).mean().item(), 4),
                   cos_mean=None if k < 2 else round(((C.sum() - k) / (k * (k - 1))).item(), 4),
                   final_disagree=rows[-1]["disagree_traj"])
        out["variants"][v] = res
        last = rows[-1]
        log(f"[traj {kind} {steps} steps] {v:16s} sum KL {res['kl_sum']:.3f} | marginal shift: injected, summed "
            f"{res['marg_local_sum']:.5f}; on the trajectory at the last step {last['marg_traj']:.5f} "
            f"(floor {last['marg_floor']:.5f}) | deviation {last['dev_rms']:.3f}, amp {last['amp']} | "
            f"tokens differing {res['final_disagree']:.3f} | cos {res['cos_adjacent']} / {res['cos_mean']}")
        del q
        V.free()
    V.REPO_OUT.mkdir(exist_ok=True)
    (V.REPO_OUT / f"traj_s{steps}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


@torch.no_grad()
def probe(kind, model, traj):
    """How much of the constant part of each layer's input moves with the sampling time.
    For the inputs u of a layer over tokens and recorded states, grouped by the time tau:
      static   |mean_all u|^2 / E|u|^2: what one shift removes (dc_share of v2_probe_inputs)
      pertime  mean_tau |mean_tau u|^2 / E|u|^2: what a shift per time step would remove
      moving   (pertime - static) / (1 - static): the share of what is left after the static
               shift that is still constant over tokens, i.e. that only a per-time shift removes."""
    sampler = V.Sampler(model)
    states = record_states(sampler, traj, seed=4321, batch=8)
    names = block_linear_names(model) + ["output_layer.linear"]
    head = "output_layer.linear"
    cur, acc = {}, {n: {} for n in names}

    def add(n, t):
        x = t.detach().double().reshape(-1, t.shape[-1])
        cur[n] = (x.sum(0), x.pow(2).sum().item(), x.shape[0])

    handles = [get_module(model, n).register_forward_pre_hook(lambda mod, inp, n=n: add(n, inp[0]))
               for n in names if n != head]
    try:
        for x, tc, tt in states:
            x, tc = x.to(sampler.device), tc.to(sampler.device)
            tt = None if tt is None else tt.to(sampler.device)
            add(head, model.trunk(x, model.cond(tc, tt)))
            key = round(tc[0].item(), 5)
            for n in names:
                s, sq, c = cur[n]
                a = acc[n].setdefault(key, [torch.zeros_like(s), 0.0, 0])
                a[0] += s
                a[1] += sq
                a[2] += c
    finally:
        for h in handles:
            h.remove()
    rows = []
    for n in names:
        groups = list(acc[n].values())
        N = sum(g[2] for g in groups)
        S = sum(g[1] for g in groups) / N
        static = (sum(g[0] for g in groups) / N).pow(2).sum().item() / S
        pertime = sum((g[0] / g[2]).pow(2).sum().item() * g[2] for g in groups) / N / S
        rows.append(dict(layer=n, static=round(static, 4), pertime=round(pertime, 4),
                         moving=round((pertime - static) / (1 - static), 4)))
    kinds = ("attn_qkv", "mlp.0", "output_layer.linear", "attn_out", "mlp.2")
    mean = {k: {m: round(sum(r[m] for r in rows if r["layer"].endswith(k)) / sum(r["layer"].endswith(k) for r in rows), 4)
                for m in ("static", "pertime", "moving")} for k in kinds}
    for k in kinds:
        log(f"[probe {kind}] {k:20s} {mean[k]}")
    V.REPO_OUT.mkdir(exist_ok=True)
    (V.REPO_OUT / "traj_probe.json").write_text(json.dumps(
        dict(model=kind, trajectories=traj, times=sorted(acc[names[0]]), mean_by_type=mean, layers=rows),
        indent=1), encoding="utf-8")


def _jsd(a, b):
    """Jensen-Shannon divergence (nats) of two count vectors."""
    p, q = a / a.sum(), b / b.sum()
    m = (p + q) / 2
    f = lambda x: (x * (x.clamp_min(1e-300).log() - m.clamp_min(1e-300).log())).sum().item()  # noqa: E731
    return (f(p) + f(q)) / 2


def unigram(kind, variants, seeds, steps_list):
    """Drift of the token frequencies of the saved final samples (the 1024-sample evaluation
    runs; no model needed). The samples of a run are split into two halves of 512; the
    comparisons are between different halves, i.e. between independent samples:
      jsd    JSD(quantised half, reference other half), mean of the two crossings
      floor  JSD(reference half 0, reference half 1): what sampling alone gives
      excess = jsd - floor: the shift of the token frequencies that every sample shares
      ce     cross-entropy (nats per token) of the quantised tokens under the unigram model of
             the reference's other half, minus the same for the reference's own tokens:
             > 0 the samples use rarer tokens than the reference, < 0 more frequent ones.
             A Gen PPL gain that comes with ce < 0 is at least partly a frequency shift.
    Over all 1024 samples: `h_pooled`, the entropy of the pooled token frequencies (corpus
    level) minus the reference's; `types`, distinct tokens used, as a ratio to the
    reference; `top1000`, the share of the reference's 1000 most frequent tokens, minus the
    reference's. Writes <output folder>/unigram.json."""
    def halves(tag, steps):
        p = V.RESULTS / "samples" / (V.nll_path(tag, steps).stem + ".pt")
        if not p.exists():
            return None
        t = torch.load(p, weights_only=True).long()
        h = t.shape[0] // 2
        return [torch.bincount(t[i * h:(i + 1) * h].flatten(), minlength=65536).double() for i in range(2)]

    ent = lambda c: -(c / c.sum() * (c / c.sum()).clamp_min(1e-300).log()).sum().item()  # noqa: E731
    xce = lambda a, b: -(a / a.sum() * ((b + 0.5) / (b + 0.5).sum()).log()).sum().item()  # noqa: E731
    rows = []
    for seed in seeds:
        for steps in steps_list:
            ref = halves(f"BF16.seed{seed}", steps)
            if ref is None:
                continue
            floor = _jsd(ref[0], ref[1])
            ce_ref = (xce(ref[0], ref[1]) + xce(ref[1], ref[0])) / 2
            r_all = ref[0] + ref[1]
            top = torch.argsort(r_all, descending=True)[:1000]
            for v in variants:
                q = halves(f"{v}.seed{seed}", steps)
                if q is None:
                    continue
                jsd = (_jsd(q[0], ref[1]) + _jsd(q[1], ref[0])) / 2
                q_all = q[0] + q[1]
                rows.append(dict(variant=v, seed=seed, steps=steps, jsd=round(jsd, 6), floor=round(floor, 6),
                                 excess=round(jsd - floor, 6),
                                 ce=round((xce(q[0], ref[1]) + xce(q[1], ref[0])) / 2 - ce_ref, 5),
                                 h_pooled=round(ent(q_all) - ent(r_all), 5),
                                 types=round((q_all > 0).sum().item() / (r_all > 0).sum().item(), 4),
                                 top1000=round((q_all[top].sum() / q_all.sum() - r_all[top].sum() / r_all.sum()).item(), 5)))
                r = rows[-1]
                log(f"[unigram {kind}] seed {seed} {steps:4d} steps {v:16s} JSD excess {1e3 * r['excess']:7.3f}e-3 "
                    f"(floor {1e3 * floor:6.3f}e-3)  CE {r['ce']:+.4f}  pooled entropy {r['h_pooled']:+.4f}  "
                    f"types x{r['types']:.3f}  top-1000 share {r['top1000']:+.4f}")
    V.REPO_OUT.mkdir(exist_ok=True)
    (V.REPO_OUT / "unigram.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["fmlm", "flm"])
    ap.add_argument("--steps", nargs="+", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="paired trajectories per variant")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--variants", nargs="+", default=DEFAULT)
    ap.add_argument("--probe", action="store_true", help="time dependence of the layer inputs only")
    ap.add_argument("--unigram", action="store_true", help="token-frequency drift of the saved samples only")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--gpu-fraction", type=float, default=None)
    args = ap.parse_args()
    flm = args.model == "flm"
    if flm:
        import v2_flm
        v2_flm.configure()
    if args.unigram:
        return unigram(args.model, args.variants + ["EMB-only"], args.seeds,
                       args.steps or ([32, 64, 128] if flm else [1, 2, 4, 8, 16]))
    V.EMBED = "bf16"
    setup_torch()
    torch.set_num_threads(8)
    if args.gpu_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    model, _, _ = V.LOAD()
    log(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}; tables in {V.REPO_OUT}")
    if args.probe:
        return probe(args.model, model, dict(V.TRAJ) if flm else {8: 16})
    for steps in args.steps or ([128] if flm else [4, 8, 16]):
        analyse(args.model, model, steps, args.n or (16 if flm else 64), args.batch or (2 if flm else 16),
                args.variants)


if __name__ == "__main__":
    main()
