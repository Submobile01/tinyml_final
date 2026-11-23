"""Record actual CUDA Linear dispatch for each quantization mode (not a benchmark)."""
import json
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch import nn
from utils.quantization import Int8Linear

result = {}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
for mode in ("w8", "w8a8", "w8a8_native"):
    layer = Int8Linear(nn.Linear(256, 256).cuda(), "w8a8" if mode == "w8a8_native" else mode,
                      "native" if mode == "w8a8_native" else "dequant").eval()
    x = torch.randn(1, 16, 256, device="cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        layer(x)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            layer(x)
            torch.cuda.synchronize()
    operators = sorted({event.key for event in prof.key_averages()})
    kernels = sorted({event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA})
    if mode == "w8a8_native":
        assert "aten::_int_mm" in operators
        assert "aten::linear" not in operators
    else:
        assert "aten::linear" in operators
        assert not any("_int_mm" in key for key in operators)
    if mode != "w8":
        assert "aten::round" in operators and "aten::amax" in operators
    result[mode] = dict(weight_dtype=str(layer.qweight.dtype), scale_dtype=str(layer.weight_scale.dtype),
                        operators=operators, cuda_kernels=kernels)
if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Backend audit saved to {args.output}")
else:
    print(json.dumps(result, indent=2))
