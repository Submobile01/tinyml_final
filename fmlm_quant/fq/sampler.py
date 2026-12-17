"""FMLM samplers.

sample_faithful  - line-by-line port of the official FMLM.generate_samples (OWT eval
                   uses gamma = 1.0). Materialises the (B, L, V) flow state.
sample_fast      - mathematically equivalent (in distribution) sampler that never
                   materialises a (B, L, V) tensor:
                   * the Gaussian state only enters the network through the linear vocab
                     embedding, so  eps @ E  ~  N(0, E^T E)  is sampled directly as
                     eta @ C  with  C^T C = E^T E  (Cholesky, d x d);
                   * the state update  z' = w_z z + w_D D + s eps  is applied in embedding
                     space:  x' = w_z x + w_D (D @ E) + s (eta @ C);
                   * the output projection, softmax and D @ E are fused per token chunk,
                     and the last step only needs an argmax.
"""
import math

import torch
import torch.nn.functional as F

from .luts import TimeMap

CAP = 30.0


def process_output(logits):
    """FLMBase._process_model_output: soft-cap then log-softmax (dtype preserved)."""
    out = CAP * torch.tanh(logits / CAP)
    return out.log_softmax(dim=-1)


def softcap_softmax(logits):
    """exp(process_output(logits)) computed as one softmax (FP32) - same distribution."""
    l = logits.float()
    return torch.softmax(CAP * torch.tanh(l / CAP), dim=-1)


class FMLMSampler:
    def __init__(self, model, seq_len=1024, device=None, fused=False, compile_mode=None):
        self.model = model
        self.L = seq_len
        self.device = device or next(model.parameters()).device
        self.V = model.vocab_size
        self.tm = TimeMap(self.V)
        self._chol = None
        # fused=True: the per-chunk "head -> softcap/softmax -> D @ E -> state update" and the
        # final "head -> argmax" run as torch.compile'd graphs (deployment / speed path).
        self.fused = fused
        self.compile_mode = compile_mode          # e.g. "reduce-overhead" (CUDA graphs)
        self._vupd = None
        self._amax = None

    def _vocab_update(self, h, x, noise, w_z, w_D, nstd):
        D = softcap_softmax(self.model.head(h))
        return w_z * x + w_D * self.model.vocab_embed(D).float() + nstd * noise

    def _last_argmax(self, h):
        return self.model.head(h).argmax(dim=-1)

    def _fused_fns(self):
        if self._vupd is None:
            self._vupd = torch.compile(self._vocab_update, dynamic=False, mode=self.compile_mode)
            self._amax = torch.compile(self._last_argmax, dynamic=False, mode=self.compile_mode)
        return self._vupd, self._amax

    # ------------------------------------------------------------------------------
    def schedule(self, steps, B, gamma=1.0):
        dev = self.device
        tau_vals = torch.linspace(0.0, 1.0, steps + 1, device=dev)
        out = []
        for i in range(steps):
            tau_curr = tau_vals[i].expand(B)
            tau_next = tau_vals[i + 1].expand(B)
            t_curr = self.tm.tau_to_t(tau_curr)
            t_next = self.tm.tau_to_t(tau_next)
            sigma_target = 1.0 - t_next
            sigma_tilde = sigma_target * math.sqrt(1.0 - gamma ** 2)
            t_tilde = 1.0 - sigma_tilde
            tau_tilde = self.tm.t_to_tau(t_tilde)
            out.append(dict(tau_curr=tau_curr, tau_tilde=tau_tilde, t_curr=t_curr,
                            t_next=t_next, sigma_target=sigma_target,
                            sigma_tilde=sigma_tilde, t_tilde=t_tilde))
        return out

    # ------------------------------------------------------------------------------
    @torch.no_grad()
    def sample_faithful(self, B, steps, gamma=1.0, generator=None):
        model, V, L = self.model, self.V, self.L
        z = torch.randn((B, L, V), device=self.device, dtype=torch.float32, generator=generator)
        for i, s in enumerate(self.schedule(steps, B, gamma)):
            log_D = process_output(model(z, s["tau_curr"], s["tau_tilde"]))
            D = log_D.exp()
            del log_D
            if i == steps - 1:
                z = D
                break
            t_curr = s["t_curr"].view(-1, 1, 1)
            t_tilde = s["t_tilde"].view(-1, 1, 1)
            weight_z = (1.0 - t_tilde) / (1.0 - t_curr)
            weight_D = (t_tilde - t_curr) / (1.0 - t_curr)
            z_tilde = weight_z * z + weight_D * D
            if gamma > 0:
                noise_std = gamma * s["sigma_target"].view(-1, 1, 1)
                mean_adj = s["sigma_tilde"].view(-1, 1, 1) - s["sigma_target"].view(-1, 1, 1)
                z = z_tilde + mean_adj * D + noise_std * torch.randn(
                    z.shape, device=z.device, dtype=z.dtype, generator=generator)
            else:
                z = z_tilde
            del D, z_tilde
        return z.argmax(dim=-1)

    # ------------------------------------------------------------------------------
    def noise_factor(self, refresh=False):
        """Upper-triangular C with C^T C = E^T E for the (possibly quantised) embedding."""
        if self._chol is None or refresh:
            emb = self.model.vocab_embed
            if hasattr(emb, "gram"):
                G = emb.gram.double()
            else:
                E = emb.embedding.detach().double()
                G = E.T @ E
            C = torch.linalg.cholesky(G).T.contiguous()
            self._chol = C.float()
        return self._chol

    def noise_embed(self, B, generator=None):
        C = self.noise_factor()
        eta = torch.randn((B, self.L, C.shape[0]), device=self.device, dtype=torch.float32,
                          generator=generator)
        return eta @ C

    def embed_probs(self, D):
        """D (B, c, V) -> D @ E through the (possibly quantised) embedding module."""
        return self.model.vocab_embed(D).float()

    @torch.no_grad()
    def sample_fast(self, B, steps, gamma=1.0, generator=None, chunk=128, record=None):
        model = self.model
        x = self.noise_embed(B, generator)
        sched = self.schedule(steps, B, gamma)
        tokens = torch.empty((B, self.L), dtype=torch.long, device=self.device)
        for i, s in enumerate(sched):
            t_cond = model.cond(s["tau_curr"], s["tau_tilde"])
            if record is not None:
                record.append(dict(step=i, x=x.detach().clone(), tau_curr=s["tau_curr"].clone(),
                                   tau_tilde=s["tau_tilde"].clone()))
            h = model.trunk(x, t_cond)
            last = i == steps - 1
            if not last:
                t_curr = s["t_curr"].view(-1, 1, 1)
                t_tilde = s["t_tilde"].view(-1, 1, 1)
                w_z = (1.0 - t_tilde) / (1.0 - t_curr)
                w_D = (t_tilde - t_curr) / (1.0 - t_curr)
                if gamma > 0:
                    noise_std = gamma * s["sigma_target"].view(-1, 1, 1)
                    w_D = w_D + (s["sigma_tilde"] - s["sigma_target"]).view(-1, 1, 1)
                else:
                    noise_std = torch.zeros_like(w_D)
                x_next = torch.empty_like(x)
                noise = self.noise_embed(B, generator)
            if self.fused:
                vupd, amax = self._fused_fns()
                for s0 in range(0, self.L, chunk):
                    hc = h[:, s0:s0 + chunk].contiguous()
                    if last:
                        tokens[:, s0:s0 + chunk] = amax(hc)
                    else:
                        x_next[:, s0:s0 + chunk] = vupd(hc, x[:, s0:s0 + chunk].contiguous(),
                                                        noise[:, s0:s0 + chunk].contiguous(),
                                                        w_z, w_D, noise_std)
                if not last:
                    x = x_next
                continue
            for s0 in range(0, self.L, chunk):
                logits = model.head(h[:, s0:s0 + chunk])
                if last:
                    tokens[:, s0:s0 + chunk] = logits.argmax(dim=-1)
                else:
                    D = process_output(logits.float()).exp()
                    x_next[:, s0:s0 + chunk] = (w_z * x[:, s0:s0 + chunk]
                                                + w_D * self.embed_probs(D)
                                                + noise_std * noise[:, s0:s0 + chunk])
                del logits
            if not last:
                x = x_next
        return tokens



@torch.no_grad()
def compare_step(ref_model, q_model, x_ref, x_q, tau_curr, tau_tilde, chunk=128):
    """Teacher-forced comparison of one network evaluation.

    Returns (mean KL(p_ref || p_q) per token, top-1 agreement, mean top-1 prob of ref
    argmax under q). Inputs are already-embedded states (B, L, d).
    """
    h_r = ref_model.trunk(x_ref, ref_model.cond(tau_curr, tau_tilde))
    h_q = q_model.trunk(x_q, q_model.cond(tau_curr, tau_tilde))
    kl_sum, agree, n = 0.0, 0, 0
    for s0 in range(0, h_r.shape[1], chunk):
        lp_r = process_output(ref_model.head(h_r[:, s0:s0 + chunk]).float())
        lp_q = process_output(q_model.head(h_q[:, s0:s0 + chunk]).float())
        kl_sum += (lp_r.exp() * (lp_r - lp_q)).sum().item()
        agree += (lp_r.argmax(-1) == lp_q.argmax(-1)).sum().item()
        n += lp_r.shape[0] * lp_r.shape[1]
        del lp_r, lp_q
    return kl_sum / n, agree / n
