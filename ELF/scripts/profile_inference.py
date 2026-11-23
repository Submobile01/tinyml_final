"""Attribute ELF inference costs without changing the production forward path."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".cache/huggingface"))
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
from configs.config import load_config_from_yaml, load_sampling_configs
from modules.layers import Attention, RMSNorm, SwiGLUFFN
import utils.quantization as quant
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch
from utils.sampling_utils import get_sampling_steps
from compare_quantization import make_model


@contextmanager
def annotations(model):
    """Add ranges only during profiling; normal latency has no hooks/patches."""
    handles = []
    for module in model.modules():
        label = None
        if isinstance(module, quant.Int8Linear):
            label = "module::native" if module.backend == "native" else "module::dequant"
        elif isinstance(module, nn.Linear):
            label = "module::fp_linear"
        elif isinstance(module, RMSNorm):
            label = "module::normalization"
        elif isinstance(module, Attention):
            label = "module::attention"
        elif isinstance(module, SwiGLUFFN):
            label = "module::ffn"
        if label is None:
            continue
        stack = []
        def before(module, args, label=label, stack=stack):
            ctx = torch.profiler.record_function(label)
            ctx.__enter__()
            stack.append(ctx)
        def after(module, args, output, stack=stack):
            stack.pop().__exit__(None, None, None)
        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after, always_call=True))

    def wrapped(fn, label):
        def call(*args, **kwargs):
            with torch.profiler.record_function(label):
                return fn(*args, **kwargs)
        return call
    try:
        with patch.object(quant, "quantize_rows", wrapped(quant.quantize_rows, "op::activation_quantization")), \
             patch.object(torch, "_int_mm", wrapped(torch._int_mm, "op::integer_gemm")), \
             patch.object(F, "linear", wrapped(F.linear, "op::floating_linear")), \
             patch.object(F, "pad", wrapped(F.pad, "op::padding")):
            yield
    finally:
        for handle in handles:
            handle.remove()


def category(event):
    ancestors = []
    current = event
    while current is not None:
        ancestors.append(current.name)
        current = current.cpu_parent
    phase = "decode" if "phase::decode" in ancestors else ("sampling" if "phase::sampling" in ancestors else "outside")
    for label, group in [("op::activation_quantization", "activation_quantization"),
                         ("op::integer_gemm", "integer_gemm"),
                         ("op::floating_linear", "floating_linear_and_autocast"),
                         ("op::padding", "padding"),
                         ("module::native", "native_rescale_bias_cast"),
                         ("module::dequant", "weight_and_activation_dequantization"),
                         ("module::normalization", "normalization")]:
        if label in ancestors:
            return phase, group
    if any("scaled_dot_product" in name or "flash_attention" in name for name in ancestors):
        return phase, "attention_kernel"
    if "module::attention" in ancestors:
        return phase, "attention_other"
    if "module::ffn" in ancestors:
        return phase, "ffn_activation_and_gating"
    if any(name in ("aten::mm", "aten::addmm", "aten::bmm") for name in ancestors):
        return phase, "standalone_matmul"
    return phase, "sampler_and_other"


def summarize(prof):
    grouped = defaultdict(lambda: dict(self_cpu_ms=0., exclusive_device_ms=0., cpu_events=0))
    events = prof.events()
    for event in events:
        if event.device_type != torch.autograd.DeviceType.CPU:
            continue
        phase, group = category(event)
        if phase == "outside":
            continue
        row = grouped[(phase, group)]
        row["self_cpu_ms"] += event.self_cpu_time_total / 1000
        row["exclusive_device_ms"] += event.self_device_time_total / 1000
        row["cpu_events"] += 1
    kernels = sorted([dict(name=e.key, calls=e.count, exclusive_device_ms=e.self_device_time_total/1000,
                           self_cpu_ms=e.self_cpu_time_total/1000)
                      for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CPU and e.key.startswith("aten::")],
                     key=lambda x: x["exclusive_device_ms"], reverse=True)
    return dict(categories=[dict(phase=phase, category=group, **row) for (phase, group), row in sorted(grouped.items())],
                top_operators=kernels[:30],
                operator_counts={e.key:e.count for e in prof.key_averages() if e.key in
                    ("aten::_int_mm", "aten::addmm", "aten::mm", "aten::round", "aten::amax", "aten::copy_", "aten::item", "cudaLaunchKernel", "cuLaunchKernel", "cudaStreamSynchronize")})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "outputs/ptq_native_int8_tensorcore/checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/inference_profile")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trace", action="store_true", help="Also save large Chrome traces in the ignored output directory")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    args.checkpoints, args.output = args.checkpoints.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    config = load_config_from_yaml("src/configs/training_configs/train_owt_ELF-B.yml")
    config.use_bf16 = True
    sc = load_sampling_configs(config.sampling_configs_path)[0]
    tokenizer = AutoTokenizer.from_pretrained("t5-small", local_files_only=True)
    models = {}
    for mode in ("fp", "w8a8", "w8a8_native"):
        model = make_model(config, tokenizer)
        if mode == "fp":
            payload = torch.load(args.checkpoints / "fp.pt", weights_only=True, mmap=True)
            model.load_state_dict(payload["state_dict"])
            del payload
        else:
            quant.load_int8(model, args.checkpoints / "w8a8.pt", "w8a8", backend="native" if mode.endswith("native") else "dequant")
        models[mode] = model.cuda().eval()

    def inputs(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        steps = get_sampling_steps(32, sc.time_schedule, config.denoiser_p_mean, config.denoiser_p_std, device="cuda")
        z = torch.randn(1, config.max_length, 512, device="cuda") * config.denoiser_noise_scale
        return steps, z, torch.cuda.get_rng_state(), torch.Generator().manual_seed(seed)

    def sampling(model, data):
        steps, z, rng, generator = data
        torch.cuda.set_rng_state(rng)
        return _generate_samples_single_batch(model, generator, z.clone(), steps, None, None, config, sc, 1, 3)

    def decode(model, z, data):
        return _dlm_decode_batch(z, model, data[0][-1].item(), config, 3)

    names = list(models)
    timings = {name: [] for name in names}
    references = {}
    with torch.inference_mode():
        for name, model in models.items():
            for seed in (900001, 900002):
                data = inputs(seed)
                decode(model, sampling(model, data), data)
            torch.cuda.synchronize()
            print(f"Warm-up complete: {name}", flush=True)
        for repeat in range(args.repeats):
            data = inputs(4200 + repeat)
            for name in names[repeat % 3:] + names[:repeat % 3]:
                model = models[name]
                start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                torch.cuda.synchronize()
                before = time.perf_counter()
                start.record()
                z = sampling(model, data)
                middle.record()
                ids = decode(model, z, data)
                end.record()
                torch.cuda.synchronize()
                timings[name].append(dict(wall_ms=(time.perf_counter()-before)*1000,
                                         sampling_stream_span_ms=start.elapsed_time(middle),
                                         decode_stream_span_ms=middle.elapsed_time(end)))
                if repeat == 0:
                    references[name] = ids.cpu()
            print(f"Unprofiled timing round {repeat+1}/{args.repeats}", flush=True)
        reports = {}
        for name in names:
            model, data = models[name], inputs(4200)
            torch.cuda.synchronize()
            print(f"Profiling {name}...", flush=True)
            with annotations(model), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False, with_stack=False, profile_memory=False) as prof:
                with torch.profiler.record_function("phase::sampling"):
                    z = sampling(model, data)
                with torch.profiler.record_function("phase::decode"):
                    ids = decode(model, z, data)
                torch.cuda.synchronize()
            if not torch.equal(ids.cpu(), references[name]):
                raise RuntimeError(f"Instrumentation changed outputs: {name}")
            if args.trace:
                prof.export_chrome_trace(str(args.output / f"{name}_trace.json"))
            report = summarize(prof)
            report["unprofiled_timings"] = timings[name]
            report["unprofiled_medians"] = {key:statistics.median(row[key] for row in timings[name]) for key in timings[name][0]}
            report["profile_output_matches_unprofiled"] = True
            reports[name] = report
            (args.output / f"{name}.json").write_text(json.dumps(report,indent=2))
            print(json.dumps(dict(mode=name, medians=report["unprofiled_medians"],
                                  attributed_device_ms=sum(row["exclusive_device_ms"] for row in report["categories"]))), flush=True)
            del prof
    metadata = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        samples_per_timing=1, sequence_length=1024, steps=32, repeats=args.repeats, timing_seeds=list(range(4200,4200+args.repeats)),
        profile_seed=4200, warmup_seeds=[900001,900002],
        notes=["Normal wall/stream timings are collected before installing hooks or enabling the profiler.",
               "CUDA event stream spans include GPU idle gaps waiting for CPU work; they are not pure GPU kernel time.",
               "Category device times are exclusive self-device times of CPU events, attributed by nested annotations without inclusive double counting.",
               "Profiler device times are diagnostic and should not be subtracted from unprofiled wall times: profiling changes CPU dispatch and clocks.",
               "Raw CUDA event counts/spans are omitted because device annotations can overlap kernel events; they are not a utilization measurement.",
               "No input/output tokenization, model loading, warm-up, or quality evaluation is included.",
               "Native input padding/output rescale are separated; weight packing is already warmed up."])
    (args.output / "protocol.json").write_text(json.dumps(metadata,indent=2))
    print(f"Profiles saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
