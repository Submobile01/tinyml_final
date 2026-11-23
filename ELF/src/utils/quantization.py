"""Inference-only dense INT8 storage with explicit dequantized/native backends."""
import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("w8", "w8a8")
BACKEND = "int8_storage_dequantize_fp_linear"
NATIVE_BACKEND = "cuda_int8_gemm_int32_accumulate_fp32_rescale"


def quantize_rows(value):
    """Symmetric [-127,127], one FP32 scale per final-dimension vector."""
    value = value.float()
    maximum = value.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(maximum > 0, maximum / 127.0, torch.ones_like(maximum))
    return (value / scale).round().clamp(-127, 127).to(torch.int8), scale


class Int8Linear(nn.Module):
    def __init__(self, linear, mode, backend="dequant"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.mode = mode
        if backend not in ("dequant", "native") or (backend == "native" and mode != "w8a8"):
            raise ValueError("Native backend requires W8A8")
        self.backend = backend
        qweight, scale = quantize_rows(linear.weight.detach())
        self.register_buffer("qweight", qweight)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.register_buffer("_packed_weight", None, persistent=False)

    def _apply(self, fn, recurse=True):
        self._packed_weight = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_weight = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _native_forward(self, x):
        if not x.is_cuda:
            raise RuntimeError("Native W8A8 requires CUDA; there is no silent floating-point fallback")
        if self.in_features * 127 * 127 > torch.iinfo(torch.int32).max:
            raise ValueError("Dot product could overflow INT32")
        shape = x.shape[:-1]
        qx, scale = quantize_rows(x.reshape(-1, self.in_features))
        m, k = qx.shape
        n = self.out_features
        # CUDA _int_mm requires M > 16 and aligned dimensions. Zero padding
        # also supports the single-row timestep/guidance embeddings.
        mp, kp, np = max(32, (m + 31) // 32 * 32), (k + 31) // 32 * 32, (n + 31) // 32 * 32
        if self._packed_weight is None:
            # Keep the transposed view column-major (stride(0) == 1). Making
            # it row-major selects a slower non-Tensor-Core CUDA kernel here.
            self._packed_weight = F.pad(self.qweight, (0, kp-k, 0, np-n)).t()
        qx = F.pad(qx, (0, kp-k, 0, mp-m)).contiguous()
        output_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            accumulated = torch._int_mm(qx, self._packed_weight)
            y = accumulated[:m, :n].float() * scale * self.weight_scale.t()
            if self.bias is not None:
                y = y + self.bias
        return y.to(output_dtype).reshape(*shape, n)

    def forward(self, x):
        if self.training:
            raise RuntimeError("Int8Linear is inference-only; call eval().")
        if self.backend == "native":
            return self._native_forward(x)
        if self.mode == "w8a8":
            qx, scale = quantize_rows(x)
            x = (qx.float() * scale).to(x.dtype)
        # Intentionally no native INT8 matmul and no persistent FP weight cache.
        weight = self.qweight.float() * self.weight_scale
        return F.linear(x, weight, self.bias)


def convert_linear_layers(model, mode, backend="dequant"):
    if mode not in MODES:
        raise ValueError(mode)
    names = []
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear):
            parent_name, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, Int8Linear(layer, mode, backend))
            names.append(name)
    model.eval().requires_grad_(False)
    return names


def export_int8(model, path, mode, source=None, backend="dequant"):
    """Save one inference state, never optimizer or duplicate FP/EMA weights."""
    converted = copy.deepcopy(model).cpu().eval()
    names = convert_linear_layers(converted, mode, backend)
    metadata = dict(format="elf_dense_int8_v1", mode=mode,
        backend=NATIVE_BACKEND if backend == "native" else BACKEND, execution_backend=backend,
        weight_scheme="symmetric_per_output_channel_int8_-127_127",
        activation_scheme="dynamic_symmetric_per_token_int8" if mode == "w8a8" else "floating_point",
        static_calibration=False, linear_names=names, source=source,
        excluded="non-Linear parameters, normalization, standalone decoder matrices",
        decoder_note="Shared backbone Linear layers also run quantized during token decoding.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(metadata=metadata, state_dict=converted.state_dict()), path)
    return metadata


def load_int8(model, path, expected_mode=None, backend=None):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    metadata = dict(payload["metadata"])
    if metadata.get("format") != "elf_dense_int8_v1":
        raise ValueError("Unsupported quantized checkpoint format")
    mode = metadata["mode"]
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"Checkpoint mode {mode} does not match {expected_mode}")
    backend = backend or metadata.get("execution_backend", "dequant")
    metadata["execution_backend"] = backend
    metadata["backend"] = NATIVE_BACKEND if backend == "native" else BACKEND
    names = convert_linear_layers(model, mode, backend)
    if names != metadata["linear_names"]:
        raise ValueError("Quantized layer manifest does not match model architecture")
    model.load_state_dict(payload["state_dict"], strict=True)
    return metadata
