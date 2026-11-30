"""The v2 pipeline (jobs_v2/v2_run.py) on FLM-B-OWT, the undistilled many-step model.

FLM has the same network as FMLM (one time input instead of two), so fq.fold and fq.gptq_aa
apply unchanged. What differs is the sampler: the original full-vocabulary Euler update, as in
flm_experiments/aligned_core.py on the handover branch (reimplemented here because that branch
is not merged; the sampling math is the same).

  python jobs_v2/v2_flm.py download                     # FLM-B-OWT, 647 MiB, pinned revision
  python jobs_v2/v2_flm.py build  --variants GPTQ-orig DC+AWQ3+SYM
  python jobs_v2/v2_flm.py eval   --variants BF16 GPTQ-orig DC+AWQ3+SYM --seeds 1 --steps 128 --batch 4
  python jobs_v2/v2_flm.py paired --seeds 1 --steps 128
  python jobs_v2/v2_flm.py summary

Use a separate FQ_ROOT for FLM (weights, samples and evals.jsonl are kept per root); `download`
copies the GPT-2 paths from FMLM_ROOT/results/paths.json if FMLM_ROOT is set. Results go to
fmlm_quant/results_v2_flm, or to fmlm_quant/$FQ_OUT for a second run with its own FQ_ROOT.
The screening stages (screen, foldcheck, rank) are FMLM-only.

Calibration: FLM trajectories of CALIB_STEPS steps. States are recorded at 16 evenly spaced
steps; sequential GPTQ, the input means, the AWQ search and the held-out choice of the team
recipe all use them. The fq.gptq Hessians of the team recipe see every step.
"""
import json
import os
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import fq.model as fm                                           # noqa: E402
from fq.common import RESULTS, paths                            # noqa: E402
from fq.genppl import fmlm_tokenizer                            # noqa: E402
from fq.sampler import FMLMSampler, process_output              # noqa: E402
import v2_run as V                                              # noqa: E402

REPO, REVISION = "david3684/FLM-B-OWT", "624471b934fdd0421757d62290f7e639f32566d3"
SHA256 = "5715258cb3aac9cc8416607a3af5ca4ce0e86db1ca0e5b67ef038d837d95233d"   # handover notes
CALIB_STEPS = 128


class FLMSampler(FMLMSampler):
    """Full-state Euler sampler of FLM: z (B, L, V) starts as Gaussian noise;
    z <- z + dt * (p(z, t) - z) / (1 - t + 1e-5); the last call returns argmax p.
    `record` receives the embedded state of 16 evenly spaced steps, in the format of
    fq.gptq_aa.record_states (x (B, L, d), tau, None)."""

    @torch.no_grad()
    def sample_fast(self, B, steps, gamma=None, generator=None, chunk=None, record=None):
        z = torch.randn((B, self.L, self.V), device=self.device, dtype=torch.float32,
                        generator=generator)
        tau = torch.linspace(0, 1, steps + 1, device=self.device)
        times = self.tm.tau_to_t(tau)
        every = max(1, steps // 16)
        for i in range(steps):
            current = tau[i].expand(B)
            if record is not None and i % every == 0:
                x = torch.einsum("blv,ve->ble", z, self.model.vocab_embed.embedding.float())
                record.append(dict(step=i, x=x, tau_curr=current.clone(), tau_tilde=None))
            probs = process_output(self.model(z, current).float()).exp()
            if i == steps - 1:
                return probs.argmax(-1)
            z = z + (times[i + 1] - times[i]) * (probs - z) / (1 - times[i] + 1e-5)

    sample_faithful = sample_fast


def load_flm(device="cuda"):
    """(model, tokenizer, paths); the checkpoint has no second time embedding."""
    from safetensors.torch import load_file
    p = paths()
    folder = pathlib.Path(p[REPO])
    sd = load_file(str(folder / "model.safetensors"))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    cfg = cfg.get("config", cfg).get("model", {})
    vocab, hidden = sd["vocab_embed.embedding"].shape
    n_blocks = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    model = fm.DIT(vocab, hidden, sd["sigma_map.mlp.2.weight"].shape[0], n_blocks,
                   int(cfg.get("n_heads", 12)))
    model.sigma_map_prime = None
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval().requires_grad_(False)
    tok = fmlm_tokenizer(p["openai-community/gpt2"])
    assert len(tok) == model.vocab_size, (len(tok), model.vocab_size)
    return model, tok, p


def download():
    import hashlib

    from huggingface_hub import snapshot_download
    folder = snapshot_download(REPO, revision=REVISION, allow_patterns=["model.safetensors", "config.json"])
    h = hashlib.sha256()
    with open(pathlib.Path(folder) / "model.safetensors", "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    assert h.hexdigest() == SHA256, f"checksum mismatch: {h.hexdigest()}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    pfile = RESULTS / "paths.json"
    p = json.loads(pfile.read_text(encoding="utf-8")) if pfile.exists() else {}
    other = os.environ.get("FMLM_ROOT")
    if other:
        src = json.loads((pathlib.Path(other) / "results" / "paths.json").read_text(encoding="utf-8"))
        p.update({k: v for k, v in src.items() if k.startswith("openai-community/")})
    p[REPO] = folder
    pfile.write_text(json.dumps(p, indent=1), encoding="utf-8")
    print("FLM checkpoint verified;", pfile)


def configure():
    """Point the v2 pipeline (module v2_run) at FLM: sampler, loader, calibration, output folder."""
    V.Sampler = FLMSampler
    V.LOAD = load_flm
    V.TRAJ = {CALIB_STEPS: 16}                      # 2 batches of 8 x 16 recorded steps
    V.HOLD = {CALIB_STEPS: 8}
    V.ORIG_CALIB = dict(n_samples=8, steps_list=(CALIB_STEPS,), batch=4)
    V.STATS_FROM_STATES = True                       # calibration rows from all recorded steps
    V.REPO_OUT = HERE.parent / os.environ.get("FQ_OUT", "results_v2_flm")   # tables of another run
    return V


def main():
    if sys.argv[1:2] == ["download"]:
        return download()
    if sys.argv[1:2] and sys.argv[1] in ("screen", "foldcheck", "rank", "smoke"):
        raise SystemExit(f"{sys.argv[1]} uses the FMLM screening states; not available for FLM")
    configure().main()


if __name__ == "__main__":
    main()
