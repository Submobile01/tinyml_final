"""Paired ELF-B PTQ comparison; all reported latency uses the actual reloaded model."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".cache/huggingface"))
sys.path.insert(0, str(ROOT / "src"))
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from configs.config import load_config_from_yaml, load_sampling_configs
from modules.model import ELF_models
from utils.quantization import export_int8, load_int8, BACKEND, NATIVE_BACKEND
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch, mask_after_eos
from utils.sampling_utils import get_sampling_steps, _forward_sample


def make_model(config, tokenizer):
    return ELF_models[config.model](text_encoder_dim=512, max_length=config.max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens, num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=tokenizer.vocab_size, num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim).eval().requires_grad_(False)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--diagnostic-samples", type=int, default=4)
    p.add_argument("--steps", type=int, choices=[32, 64], default=32)
    p.add_argument("--seed", type=int, default=4200)
    p.add_argument("--include-native", action="store_true", help="Compare native W8A8 using the same stored W8A8 weights")
    p.add_argument("--tensorrt-directory", type=Path, help="Compare FP and static INT8 TensorRT velocity engines; PyTorch decoder for all modes")
    p.add_argument("--tensorrt-control-directory", type=Path, help="Add a matched INT8 control engine to the same timed comparison")
    p.add_argument("--allow-reference-drift", action="store_true", help="Research only: retain a failed numerical screen and assess actual generated-text quality")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/quantization_comparison")
    args = p.parse_args()
    if args.samples < 1 or not 1 <= args.diagnostic_samples <= args.samples:
        p.error("Require samples >= diagnostic-samples >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA")
    args.output = args.output.resolve()
    if (args.tensorrt_control_directory or args.allow_reference_drift) and not args.tensorrt_directory:
        p.error("TensorRT research options require --tensorrt-directory")
    if args.tensorrt_directory:
        args.tensorrt_directory = args.tensorrt_directory.resolve()
        if args.include_native:
            p.error("Choose TensorRT comparison or --include-native")
        calibration = json.loads((args.tensorrt_directory / "calibration.json").read_text())
        engine_validation = json.loads((args.tensorrt_directory / "validation.json").read_text())
        if not engine_validation.get("passed", False) and not args.allow_reference_drift:
            p.error("TensorRT engines have not passed reference validation; run prepare_tensorrt.py first")
        if not engine_validation.get("passed", False):
            print("EXPERIMENTAL: reference agreement failed; results are not validated deployment evidence", flush=True)
        if set(calibration["calibration_seeds"]) & set(range(args.seed, args.seed + args.samples)):
            p.error("Evaluation seeds must be separate from calibration seeds")
        if args.steps != calibration["steps"]:
            p.error("Use the calibrated step count")
        if args.tensorrt_control_directory:
            args.tensorrt_control_directory = args.tensorrt_control_directory.resolve()
            control_calibration = json.loads((args.tensorrt_control_directory / "calibration.json").read_text())
            control_validation = json.loads((args.tensorrt_control_directory / "validation.json").read_text())
            if not control_validation.get("passed", False) and not args.allow_reference_drift:
                p.error("Control engine failed reference validation")
            if control_calibration['checkpoint_sha256'] != calibration['checkpoint_sha256'] or control_calibration['steps'] != args.steps:
                p.error("Control checkpoint and step count must match")
            if set(control_calibration['calibration_seeds']) & (set(range(args.seed,args.seed+args.samples)) | {900001,900002}):
                p.error("Control calibration seeds overlap evaluation/warm-up")
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    config = load_config_from_yaml("src/configs/training_configs/train_owt_ELF-B.yml")
    sc = next(s for s in load_sampling_configs(config.sampling_configs_path) if args.steps in s.num_sampling_steps)
    config.use_bf16 = True
    config.use_compile = False
    tokenizer = AutoTokenizer.from_pretrained("t5-small", local_files_only=True)
    source = calibration["checkpoint"] if args.tensorrt_directory else hf_hub_download("embedded-language-flows/ELF-B-owt-torch", "checkpoint_95085", local_files_only=True)
    if args.tensorrt_directory:
        import hashlib
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != calibration["checkpoint_sha256"]:
            raise RuntimeError("TensorRT calibration checkpoint changed; rebuild the engines")
    payload = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    baseline = make_model(config, tokenizer)
    baseline.load_state_dict(payload["state_dict"] if args.tensorrt_directory else (payload.get("ema_params1") or payload["params"]), strict=True)
    del payload
    checkpoints = args.output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    torch.save(dict(state_dict=baseline.state_dict()), checkpoints / "fp.pt")
    models = {"fp": baseline}
    manifests = {}
    for mode in (() if args.tensorrt_directory else ("w8", "w8a8")):
        print(f"Exporting and reloading {mode}...", flush=True)
        manifests[mode] = export_int8(baseline, checkpoints / f"{mode}.pt", mode,
            source=dict(repo="embedded-language-flows/ELF-B-owt-torch", snapshot=Path(source).parent.name))
        models[mode] = make_model(config, tokenizer)
        load_int8(models[mode], checkpoints / f"{mode}.pt", mode)
    if args.include_native:
        models["w8a8_native"] = make_model(config, tokenizer)
        manifests["w8a8_native"] = load_int8(models["w8a8_native"], checkpoints / "w8a8.pt", "w8a8", backend="native")
    for model in models.values():
        model.cuda().eval()
    if args.tensorrt_directory:
        from utils.tensorrt_backend import TensorRTVelocity
        for mode in ("fp", "int8"):
            models[f"trt_{mode}"] = TensorRTVelocity(baseline, args.tensorrt_directory / f"{mode}.engine")
        if args.tensorrt_control_directory:
            models["trt_control"] = TensorRTVelocity(baseline, args.tensorrt_control_directory / "int8.engine")
        if set(calibration["calibration_seeds"]) & {900001, 900002}:
            p.error("Calibration seeds must differ from warm-up seeds")
    names = list(models)
    results = {name: [] for name in names}
    latencies = {name: [] for name in names}
    diagnostics = []
    schedules = []

    def inputs(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        steps = get_sampling_steps(args.steps, sc.time_schedule, config.denoiser_p_mean,
                                   config.denoiser_p_std, device="cuda", dtype=torch.float32)
        z = torch.randn((1, config.max_length, 512), device="cuda", dtype=torch.float32) * config.denoiser_noise_scale
        return steps, z, torch.cuda.get_rng_state(), torch.Generator().manual_seed(seed)

    def sample(model, steps, z, cuda_rng, generator, velocity_observer=None, trajectory_observer=None):
        torch.cuda.set_rng_state(cuda_rng)
        return _generate_samples_single_batch(model=model, generator=generator, z=z.clone(),
            t_steps=steps, cond_seq=None, cond_seq_mask=None, config=config,
            sampling_config=sc, cfg_scale=1, self_cond_cfg_scale=3,
            velocity_observer=velocity_observer, trajectory_observer=trajectory_observer)

    def decode(model, latent, steps):
        return _dlm_decode_batch(latent, model, steps[-1].item(), config, 3)

    with torch.inference_mode():
        # Distinct warm-up seeds. Dynamic activation scales require no calibration.
        for name, model in models.items():
            for seed in (900001, 900002):
                steps, z, rng, g = inputs(seed)
                decode(model, sample(model, steps, z, rng, g), steps)
            print(f"Warmed up {name}", flush=True)
        for index in range(args.samples):
            seed = args.seed + index
            steps, z, rng, g = inputs(seed)
            schedules.append(dict(seed=seed, timesteps=steps.cpu().tolist()))
            # Rotate execution order to reduce systematic thermal/order bias.
            order = names[index % len(names):] + names[:index % len(names)]
            for name in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                latent = sample(models[name], steps, z, rng, g)
                ids = decode(models[name], latent, steps)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                latencies[name].append(seconds)
                ids = mask_after_eos(ids, tokenizer.eos_token_id, tokenizer.pad_token_id)
                text = tokenizer.decode(ids[0].cpu().tolist(), skip_special_tokens=True)
                results[name].append(dict(id=index, seed=seed, generated=text, inference_seconds=seconds))

            if index < args.diagnostic_samples:
                calls, states = [], []
                def observe_velocity(state, t, previous, velocity, prediction):
                    assert state.dtype == velocity.dtype == torch.float32
                    calls.append(tuple(tensor.detach().clone() for tensor in (state, t, previous, velocity)))
                def observe_state(i, state, previous):
                    assert state.dtype == torch.float32
                    states.append((state.detach().clone(), previous.detach().clone()))
                base_latent = sample(models["fp"], steps, z, rng, g, observe_velocity, observe_state)
                # Verify observer instrumentation does not change the trajectory.
                check_latent = sample(models["fp"], steps, z, rng, g)
                if not torch.equal(base_latent, check_latent):
                    raise RuntimeError("Baseline RNG replay/instrumentation parity failed")
                for name in names[1:]:
                    local = []
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for state, t, previous, velocity in calls:
                            prediction, _ = _forward_sample(models[name], state, t, previous, config,
                                cfg_scale=1, self_cond_cfg_scale=3,
                                cond_seq=torch.zeros_like(state), cond_seq_mask=torch.zeros_like(state[..., 0]))
                            local.append(((prediction - velocity).square().mean().item(), velocity.square().mean().item()))
                    def drift(i, state, previous):
                        assert state.dtype == torch.float32
                        diagnostics.append(dict(seed=seed, mode=name, step=i,
                            evaluation_t=calls[i][1][0].item(), t_next=steps[i + 1].item(),
                            velocity_mse=local[i][0], baseline_velocity_ms=local[i][1],
                            latent_mse=(state - states[i][0]).square().mean().item(),
                            self_condition_mse=(previous - states[i][1]).square().mean().item()))
                    sample(models[name], steps, z, rng, g, trajectory_observer=drift)
                del calls, states, base_latent, check_latent
            print(f"Paired samples {index + 1}/{args.samples}", flush=True)

    for name in names:
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        (folder / "samples.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results[name]), encoding="utf-8")
    (args.output / "trajectory_metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in diagnostics))
    # Release generation models before loading the independent quality evaluator.
    del model, baseline, models, latent, z, ids
    torch.cuda.empty_cache()
    from utils.metrics_utils import Metrics
    metrics = Metrics(str(ROOT.parent / ".cache/models/gpt2-large"), 1, 1024)
    summary = []
    for name in names:
        metrics.reset()
        texts = [row["generated"] for row in results[name] if row["generated"].strip()]
        quality = metrics.record_generative_perplexity(texts, 1024)
        rows = [row for row in diagnostics if row["mode"] == name]
        last = [row for row in rows if row["step"] == args.steps - 1]
        checkpoint_name = "w8a8" if name == "w8a8_native" else name
        artifact = args.tensorrt_directory / f"{name[4:]}.engine" if name.startswith("trt_") else checkpoints / f"{checkpoint_name}.pt"
        if name == "trt_control":
            artifact = args.tensorrt_control_directory / "int8.engine"
        summary.append(dict(mode=name, checkpoint_bytes=artifact.stat().st_size,
            quantized_linear_count=((len(control_calibration["activation_maxima"]) - len(control_calibration.get("excluded_linear_names", []))) if name == "trt_control" else (len(calibration["activation_maxima"]) - len(calibration.get("excluded_linear_names", [])))) if args.tensorrt_directory and name in ("trt_int8", "trt_control") else (0 if args.tensorrt_directory else None),
            reference_validation_passed=(control_validation["passed"] if name == "trt_control" else engine_validation["passed"]) if args.tensorrt_directory and name in ("trt_int8", "trt_control") else None,
            backend="TensorRT velocity / PyTorch decoder" if name.startswith("trt_") else ("floating_point" if name == "fp" else (NATIVE_BACKEND if name == "w8a8_native" else BACKEND)),
            velocity_rmse=statistics.mean(row["velocity_mse"] for row in rows)**0.5 if rows else 0,
            velocity_relative_rmse=(sum(row["velocity_mse"] for row in rows) / max(sum(row["baseline_velocity_ms"] for row in rows), 1e-30))**0.5 if rows else 0,
            final_latent_rms=statistics.mean(row["latent_mse"] for row in last)**0.5 if last else 0,
            median_sampling_seconds=statistics.median(latencies[name]),
            mean_sampling_seconds=statistics.mean(latencies[name]),
            ppl=quality["ppl"], entropy=quality["mean_entropy"], scored_samples=len(texts)))
    protocol = dict(samples=args.samples, diagnostic_samples=args.diagnostic_samples, steps=args.steps,
        evaluation_seeds=[args.seed + i for i in range(args.samples)], warmup_seeds=[900001, 900002],
        calibration=calibration if args.tensorrt_directory else "none; dynamic per-token activation absmax at every Linear call",
        conditioning="unconditional OWT; identical zero conditioning and initial self-conditioning",
        paired_noise="identical initial noise and replayed CUDA RNG for every SDE noise injection",
        local_error="same baseline z_back/t/self-conditioning; velocity=(x_pred-z)/max(1-t,t_eps)",
        drift="RMS over latent elements after each update; own evolving self-conditioning per model",
        latent_updates="FP32", precision="FP32 parameters / repository BF16 autocast; native W8A8 uses INT32 accumulation and FP32 rescaling, then casts to the linear output dtype",
        native_weight_layout="column-major padded INT8 cache; all dimensions padded to multiples of 32" if args.include_native else None,
        solver=sc.sampling_method, gamma=sc.sde_gamma, guidance=3, batch_size=1,
        timing="two warm-up full trajectories per mode; CUDA synchronized sampling plus final model decoding; excludes loading, diagnostics and tokenizer; rotating mode order",
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        source_checkpoint=source, source_checkpoint_bytes=Path(source).stat().st_size,
        manifests=manifests, schedules=schedules)
    if args.tensorrt_directory:
        protocol["tensorrt_build"] = json.loads((args.tensorrt_directory / "build.json").read_text())
        protocol["engine_validation"] = engine_validation
        protocol["allow_reference_drift"] = args.allow_reference_drift
        if args.tensorrt_control_directory:
            protocol["control_calibration"] = control_calibration
            protocol["control_validation"] = control_validation
        protocol["precision"] = "Baseline BF16 autocast; strongly typed TensorRT explicit Q/DQ with FP32 elsewhere; common PyTorch floating decoder; FP32 latent updates"
        protocol["size_note"] = "TensorRT sizes are velocity engines only; the common PyTorch decoder/checkpoint is additionally required"
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
