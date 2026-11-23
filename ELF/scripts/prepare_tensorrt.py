"""Calibrate static per-tensor activations, export explicit INT8 Q/DQ, build engines."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".cache/huggingface"))
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
from configs.config import load_config_from_yaml, load_sampling_configs
from compare_quantization import make_model
from utils.generation_utils import _generate_samples_single_batch
from utils.sampling_utils import get_sampling_steps
from utils.tensorrt_backend import build_engine, TensorRTVelocity


class DequantizeWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, scale, zero):
        return weight.float() * scale[:, None]

    @staticmethod
    def symbolic(g, weight, scale, zero):
        return g.op("DequantizeLinear", weight, scale, zero, axis_i=0)


class StaticLinear(nn.Module):
    def __init__(self, linear, activation_max, channel_max=None, alpha=None, input_scale=None):
        super().__init__()
        smooth = torch.ones(linear.in_features, device=linear.weight.device)
        if input_scale is not None:
            smooth = torch.as_tensor(input_scale, device=linear.weight.device, dtype=torch.float32)
            activation_max = (torch.as_tensor(channel_max, device=smooth.device) / smooth).max().item()
        elif channel_max is not None and alpha is not None:
            channel_max = torch.tensor(channel_max, device=linear.weight.device)
            # SmoothQuant-style exact reparameterization: (x/s) @ (W*s).T.
            weight_max = linear.weight.detach().abs().amax(0).clamp_min(1e-5)
            smooth = (channel_max.pow(alpha) / weight_max.pow(1-alpha)).clamp_min(1e-5)
            activation_max = (channel_max / smooth).max().item()
        self.register_buffer("input_scale", smooth)
        weight = linear.weight.detach() * smooth
        self.bias = linear.bias
        self.register_buffer("activation_scale", torch.tensor(max(activation_max / 127, 1e-12)))
        self.register_buffer("activation_zero", torch.tensor(0, dtype=torch.int32))
        self.register_buffer("weight_scale", weight.abs().amax(1).clamp_min(1e-12) / 127)
        self.register_buffer("qweight", (weight / self.weight_scale[:, None]).round().clamp(-128,127).to(torch.int8))
        self.register_buffer("weight_zero", torch.zeros(linear.out_features, dtype=torch.int8))

    def forward(self, x):
        x = torch.fake_quantize_per_tensor_affine(x.float() / self.input_scale, self.activation_scale,
                                                 self.activation_zero, -128, 127)
        weight = DequantizeWeight.apply(self.qweight, self.weight_scale, self.weight_zero)
        return F.linear(x, weight, self.bias)


class VelocityExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, guidance):
        return self.model(x, t, deterministic=True, self_cond_cfg_scale=guidance)[0].float()


def static_copy(model, maxima, channel_maxima=None, alpha=None, excluded=(), input_scales=None):
    quantized = copy.deepcopy(model)
    for name, layer in list(quantized.named_modules()):
        if isinstance(layer, nn.Linear) and name not in excluded:
            parent, _, leaf = name.rpartition(".")
            setattr(quantized.get_submodule(parent), leaf, StaticLinear(layer, maxima[name],
                channel_maxima[name] if channel_maxima else None, alpha,
                input_scales[name] if input_scales else None).to(layer.weight.device))
    return quantized


@torch.no_grad()
def search_salient_scales(model, channel_maxima, importance, samples, fraction, factors=(1., 2., 3., 4.)):
    """Lab Q6-style top-channel scaling, scored with joint static W8A8 rounding.

    Symmetric per-output-channel INT8 replaces the lab's asymmetric grouped
    3-bit quantizer, to keep compatibility with TensorRT INT8 GEMM.
    """
    scales, searches = {}, {}
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for name, layer in model.named_modules():
            if not isinstance(layer, nn.Linear):
                continue
            x = torch.cat(samples[name]).to(layer.weight.device)
            score = importance[name].to(layer.weight.device)
            count = max(1, int(layer.in_features * fraction))
            indices = score.topk(count).indices
            reference = F.linear(x, layer.weight, layer.bias)
            candidates = []
            for factor in factors:
                scale = torch.ones(layer.in_features, device=x.device)
                scale[indices] = factor
                q = StaticLinear(layer, 0., channel_maxima[name], input_scale=scale).to(x.device)
                prediction = q(x)
                error = (prediction-reference).square().mean().item()
                candidates.append(dict(factor=factor, output_mse=error))
            best = min(candidates, key=lambda r:r['output_mse'])
            chosen = torch.ones(layer.in_features, device=x.device)
            chosen[indices] = best['factor']
            scales[name] = chosen.cpu().tolist()
            searches[name] = dict(salient_indices=indices.cpu().tolist(), factor=best['factor'],
                samples=x.shape[0], candidates=candidates, reference_mean_square=reference.square().mean().item())
            print(f"Salient scale {name}: {best['factor']:g}", flush=True)
    finally:
        torch.set_float32_matmul_precision(old_precision)
    return scales, searches


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/ptq_native_int8_tensorcore/checkpoints/fp.pt")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/tensorrt_static")
    p.add_argument("--calibration-samples", type=int, default=8)
    p.add_argument("--calibration-seed", type=int, default=70000)
    p.add_argument("--build-only", action="store_true", help="Reuse exported ONNX files")
    p.add_argument("--export-only", action="store_true", help="Calibrate and export without building engines")
    p.add_argument("--smooth-alpha", type=float, default=0.5, help="Static channel balancing exponent")
    p.add_argument("--no-smoothing", action="store_true", help="Reproduce naive absmax quantization")
    p.add_argument("--exclude-ffn-output", action="store_true", help="Keep the 12 outlier-heavy FFN output projections floating point")
    p.add_argument("--exclude-ffn", action="store_true", help="Keep both projections in each of the 12 FFNs floating point")
    p.add_argument("--exclude-linear", action="append", default=[], help="Additional named linear layer to keep floating point")
    p.add_argument("--scaling-method", choices=["smoothquant", "salient"], default="smoothquant")
    p.add_argument("--salient-fraction", type=float, default=0.01)
    p.add_argument("--salient-factors", type=float, nargs="+", default=[1.,2.,3.,4.], help="Use just 1 for the unscaled control")
    args = p.parse_args()
    if args.build_only and args.export_only:
        p.error("Choose --build-only or --export-only")
    if args.calibration_samples < 1:
        p.error("calibration-samples must be positive")
    if not 0 <= args.smooth_alpha <= 1:
        p.error("smooth-alpha must be in [0,1]")
    if not 0 < args.salient_fraction <= 1 or (args.scaling_method == "salient" and args.no_smoothing):
        p.error("Require fraction in (0,1]; --no-smoothing cannot accompany salient scaling")
    if any(not 1 <= f <= 100 for f in args.salient_factors):
        p.error("salient-factors must be finite values in [1,100]")
    args.checkpoint, args.output = args.checkpoint.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    config = load_config_from_yaml("src/configs/training_configs/train_owt_ELF-B.yml")
    config.use_bf16 = True
    sc = load_sampling_configs(config.sampling_configs_path)[0]
    tokenizer = AutoTokenizer.from_pretrained("t5-small", local_files_only=True)
    model = make_model(config, tokenizer)
    payload = torch.load(args.checkpoint, weights_only=True, mmap=True)
    model.load_state_dict(payload["state_dict"])
    del payload
    model.cuda()
    if not args.build_only:
        maxima, calls, handles, schedules, channel_maxima = {}, {}, [], [], {}
        importance, search_samples = {}, {}
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                maxima[name] = torch.zeros((), device="cuda")
                channel_maxima[name] = torch.zeros(module.in_features, device="cuda")
                calls[name] = 0
                importance[name] = torch.zeros(module.in_features, device="cuda")
                search_samples[name] = []
                def observe(module, inputs, name=name):
                    maxima[name] = torch.maximum(maxima[name], inputs[0].detach().float().abs().amax())
                    channel_maxima[name] = torch.maximum(channel_maxima[name], inputs[0].detach().float().reshape(-1, module.in_features).abs().amax(0))
                    calls[name] += 1
                    if args.scaling_method == "salient":
                        flat = inputs[0].detach().float().reshape(-1, module.in_features)
                        importance[name] += flat.abs().mean(0)
                        # Deterministic stratified positions; never consume sampler RNG.
                        n = flat.shape[0]
                        ids = [(calls[name]*37) % n, (calls[name]*37+n//2) % n] if n > 1 else [0]
                        search_samples[name].append(flat[ids].cpu())
                handles.append(module.register_forward_pre_hook(observe))
        with torch.inference_mode():
            for seed in range(args.calibration_seed, args.calibration_seed + args.calibration_samples):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                steps = get_sampling_steps(32, sc.time_schedule, config.denoiser_p_mean,
                    config.denoiser_p_std, device="cuda")
                z = torch.randn(1, config.max_length, 512, device="cuda") * config.denoiser_noise_scale
                _generate_samples_single_batch(model, torch.Generator().manual_seed(seed), z, steps,
                    None, None, config, sc, 1, 3)
                schedules.append(dict(seed=seed, timesteps=steps.cpu().tolist()))
                print(f"Calibrated full trajectory {seed}", flush=True)
        for handle in handles:
            handle.remove()
        if any(count != 32 * args.calibration_samples for count in calls.values()):
            raise RuntimeError(f"Unexpected calibration coverage: {calls}")
        maxima = {name: value.item() for name, value in maxima.items()}
        channel_maxima = {name: value.cpu().tolist() for name, value in channel_maxima.items()}
        alpha = None if args.no_smoothing else args.smooth_alpha
        if set(args.exclude_linear) - set(maxima):
            raise ValueError("Unknown --exclude-linear name")
        excluded = [name for name in maxima if name in args.exclude_linear or (args.exclude_ffn_output and name.endswith('.mlp.w3')) or (args.exclude_ffn and '.mlp.' in name)]
        input_scales, searches = None, None
        if args.scaling_method == "salient":
            input_scales, searches = search_salient_scales(model, channel_maxima, importance, search_samples, args.salient_fraction, args.salient_factors)
            alpha = None
        calibration = dict(method="absmax static symmetric per-tensor activation; per-output-channel weights",
            quantized_range=[-128, 127], scale_denominator=127,
            activation_maxima=maxima, calls=calls, schedules=schedules,
            channel_maxima=channel_maxima, smoothing_alpha=alpha,
            excluded_linear_names=excluded,
            scaling_method=args.scaling_method, input_scales=input_scales, salient_search=searches,
            salient_fraction=args.salient_fraction if searches else None,
            calibration_seeds=[s["seed"] for s in schedules], steps=32,
            conditioning="unconditional OWT; self-conditioning guidance 3", decoder="unchanged PyTorch",
            checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2))
        quantized = static_copy(model, maxima, channel_maxima, alpha, excluded, input_scales)
        example = (torch.randn(1, 1024, 1024, device="cuda"),
                   torch.tensor([0.5], device="cuda"), torch.tensor([3.], device="cuda"))
        import onnx
        for name, network in (("fp", model), ("int8", quantized)):
            print(f"Exporting {name} ONNX...", flush=True)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                torch.onnx.export(VelocityExport(network).eval(), example,
                    str(args.output / f"{name}.onnx"), opset_version=17, dynamo=False,
                    input_names=["x", "t", "guidance"], output_names=["prediction"],
                    do_constant_folding=True)
            graph = onnx.load(str(args.output / f"{name}.onnx"))
            onnx.checker.check_model(graph)
            q_count = sum(n.op_type == "QuantizeLinear" for n in graph.graph.node)
            if name == "int8" and q_count < len(maxima) - len(excluded):
                raise RuntimeError(f"Missing explicit quantization nodes: {q_count}")
            del graph
        del quantized
    if args.export_only:
        return
    model.cpu()
    torch.cuda.empty_cache()
    for name in ("fp", "int8"):
        engine_path = args.output / f"{name}.engine"
        if not args.build_only or not engine_path.exists():
            print(f"Building TensorRT {name} engine...", flush=True)
            build_engine(args.output / f"{name}.onnx", engine_path)
        print(f"Ready: {engine_path}", flush=True)
    import tensorrt as trt
    (args.output / "build.json").write_text(json.dumps(dict(tensorrt=trt.__version__,
        torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        precision="Strongly typed explicit Q/DQ INT8 linear regions; FP32 elsewhere; TF32 disabled",
        shape=[1, 1024, 1024], decoder="PyTorch floating point", workspace_bytes=1 << 30), indent=2))
    # Validate engines against their own exported arithmetic on unseen sampler states.
    calibration = json.loads((args.output / "calibration.json").read_text())
    validation_seed = 81000
    if validation_seed in calibration["calibration_seeds"]:
        raise ValueError("Validation seed overlaps calibration")
    model.cuda()
    quantized = static_copy(model, calibration["activation_maxima"], calibration.get("channel_maxima"), calibration.get("smoothing_alpha"), calibration.get("excluded_linear_names", []), calibration.get("input_scales"))
    engines = {name: TensorRTVelocity(model, args.output / f"{name}.engine") for name in ("fp", "int8")}
    errors = []
    with torch.inference_mode():
        torch.manual_seed(validation_seed)
        torch.cuda.manual_seed_all(validation_seed)
        steps = get_sampling_steps(32, sc.time_schedule, config.denoiser_p_mean,
                                  config.denoiser_p_std, device="cuda")
        z = torch.randn(1, 1024, 512, device="cuda") * config.denoiser_noise_scale
        def check(state, t, previous, velocity, prediction):
            x = torch.cat([state, previous], -1)
            guidance = torch.full_like(t, 3.)
            precision = torch.get_float32_matmul_precision()
            # Disabling autocast alone does not disable TF32. Match the engine's
            # strict FP32 arithmetic when validating the exported computation.
            torch.set_float32_matmul_precision("highest")
            try:
                for name, reference in (("fp", model), ("int8", quantized)):
                    with torch.amp.autocast("cuda", enabled=False):
                        expected = reference(x, t, self_cond_cfg_scale=guidance)[0]
                        actual = engines[name](x, t, self_cond_cfg_scale=guidance)[0]
                    if not torch.isfinite(actual).all():
                        raise RuntimeError(f"Nonfinite TensorRT output: {name}")
                    rmse = (actual - expected).square().mean().sqrt().item()
                    relative = rmse / max(expected.square().mean().sqrt().item(), 1e-12)
                    errors.append(dict(mode=name, timestep=t[0].item(), rmse=rmse, relative_rmse=relative))
            finally:
                torch.set_float32_matmul_precision(precision)
        _generate_samples_single_batch(model, torch.Generator().manual_seed(validation_seed), z,
            steps, None, None, config, sc, 1, 3, velocity_observer=check)
    validation = dict(seed=validation_seed, reference="FP32 exported graph arithmetic; INT8 reference uses static fake quantization",
        rows=errors, max_relative_rmse=max(row["relative_rmse"] for row in errors))
    validation["passed"] = validation["max_relative_rmse"] <= 0.05
    (args.output / "validation.json").write_text(json.dumps(validation, indent=2))
    if validation["max_relative_rmse"] > 0.05:
        raise RuntimeError("Engine output differs from export reference by >5% relative RMS; inspect validation.json")
    print(f"Engine validation passed: maximum relative RMS {validation['max_relative_rmse']:.6f}", flush=True)


if __name__ == "__main__":
    main()
