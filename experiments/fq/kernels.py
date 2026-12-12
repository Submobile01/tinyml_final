"""BF16 baseline and the deployed FMLM vocabulary embedding."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BF16Linear(nn.Module):
    """Plain BF16 weights (the optimised BF16 baseline: no per-call FP32->BF16 casts)."""

    def __init__(self, weight, bias=None):
        super().__init__()
        self.register_buffer("w", weight.detach().to(torch.bfloat16).contiguous())
        self.bias = None if bias is None else nn.Parameter(bias.detach().to(torch.bfloat16),
                                                           requires_grad=False)
        self.N, self.K = self.w.shape

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.to(torch.bfloat16), self.w, self.bias)


class LowpEmbed(nn.Module):
    """Vocab embedding x (B, L, V) @ E (V, d) through a low-precision linear (W = E^T)."""

    def __init__(self, emb_layer, kind):
        super().__init__()
        E = emb_layer.embedding.detach()
        Wt = E.T.contiguous()
        self.kind = kind
        if kind == "nvfp4t":
            from .nvfp4 import NVFP4LinearT
            from .quant import QSpec, fake_quant
            self.lin = NVFP4LinearT(Wt)
            Wp = F.pad(Wt.float(), (0, self.lin.Kp - Wt.shape[1], 0, self.lin.Np - Wt.shape[0]))
            deq = fake_quant(Wp, QSpec("nvfp4"))[:Wt.shape[0], :Wt.shape[1]]
        else:
            self.lin = BF16Linear(Wt, None)
            deq = self.lin.w.float()
        E = deq.T.double()                                          # (V, d) dequantised
        self.register_buffer("gram", (E.T @ E).contiguous())        # (d, d) for the noise factor
        self.vocab, self.dim = E.shape

    def forward(self, x):
        return self.lin(x).float()
