"""Single-GPU unconditional ELF-B inference, without training/evaluation extras."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".cache" / "huggingface"))
sys.path.insert(0, str(ROOT / "src"))

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from configs.config import load_config_from_yaml, load_sampling_configs
from modules.model import ELF_models
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch, mask_after_eos
from utils.sampling_utils import get_sampling_steps
from utils.quantization import export_int8, load_int8


def main():
    # Generated text may contain Unicode even on a legacy Windows console.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--quiet", action="store_true", help="Print progress instead of full sample text")
    parser.add_argument("--reference-seed", action="store_true", help="Reset RNG after model setup, as upstream eval.py does")
    parser.add_argument("--quantization", choices=["none", "w8", "w8a8"], default="none")
    parser.add_argument("--quant-backend", choices=["dequant", "native"], default=None)
    parser.add_argument("--quantized-checkpoint", type=Path, help="Reload a previously exported INT8 checkpoint")
    parser.add_argument("--export-quantized", type=Path, help="Export INT8 inference state, then reload it before sampling")
    parser.add_argument("--tensorrt-engine", type=Path, help="Optional fixed-shape TensorRT velocity engine; retain PyTorch decoding")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "inference_smoke")
    args = parser.parse_args()
    if args.tensorrt_engine and (args.quantization != "none" or args.batch_size != 1):
        parser.error("TensorRT requires batch-size 1 and cannot combine with --quantization")
    if args.quant_backend == "native" and args.quantization != "w8a8":
        parser.error("--quant-backend native requires --quantization w8a8")
    if args.quantization == "none" and (args.quantized_checkpoint or args.export_quantized):
        parser.error("Specify --quantization w8 or w8a8 for INT8 checkpoints")
    if args.quantized_checkpoint and args.export_quantized:
        parser.error("Choose reload or export, not both")
    for field in ("output", "quantized_checkpoint", "export_quantized", "tensorrt_engine"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.resolve())
    if args.samples < 1 or args.steps < 1 or args.batch_size < 1:
        parser.error("samples, steps and batch-size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install the CUDA-enabled PyTorch build.")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    # Resolve the upstream config's relative sampling path from the repo root.
    os.chdir(ROOT)
    config = load_config_from_yaml(str(ROOT / "src/configs/training_configs/train_owt_ELF-B.yml"))
    sampling_configs = load_sampling_configs(config.sampling_configs_path)
    sc = next((s for s in sampling_configs if args.steps in s.num_sampling_steps), sampling_configs[0])
    config.use_bf16 = True
    config.use_compile = False
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    print("Loading tokenizer and pretrained ELF-B checkpoint...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config.encoder_model_name)
    repo = "embedded-language-flows/ELF-B-owt-torch"
    filename = "checkpoint_95085"
    checkpoint_path = args.quantized_checkpoint or hf_hub_download(repo, filename)
    load_start = time.perf_counter()
    print(f"Loading checkpoint from disk ({Path(checkpoint_path).stat().st_size / 2**20:.0f} MiB)...", flush=True)
    if not args.quantized_checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        weights = checkpoint.get("ema_params1") or checkpoint["params"]
    print("Building ELF-B and copying pretrained weights...", flush=True)
    model = ELF_models[config.model](
        text_encoder_dim=512, max_length=config.max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=tokenizer.vocab_size,
        num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim,
    )
    if not args.quantized_checkpoint:
        model.load_state_dict(weights, strict=True)
        del weights, checkpoint
    quant_metadata = None
    if args.quantization != "none":
        quant_path = args.quantized_checkpoint or args.export_quantized or (args.output / f"{args.quantization}.pt")
        if not args.quantized_checkpoint:
            export_int8(model, quant_path, args.quantization,
                        source=dict(repo=repo, filename=filename, snapshot=Path(checkpoint_path).parent.name),
                        backend=args.quant_backend or "dequant")
        quant_metadata = load_int8(model, quant_path, expected_mode=args.quantization, backend=args.quant_backend)
        print(f"Quantization: {args.quantization}; backend: {quant_metadata['backend']}", flush=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    if args.tensorrt_engine:
        from utils.tensorrt_backend import TensorRTVelocity
        model = TensorRTVelocity(model, args.tensorrt_engine)
    if args.reference_seed:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.cuda.synchronize()
    print(f"Model ready in {time.perf_counter() - load_start:.2f}s. Starting {args.steps}-step sampling...", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    partial_samples = args.output / "samples.jsonl.partial"
    partial_samples.write_text("", encoding="utf-8")
    records = []
    with torch.inference_mode():
        for i in range(0, args.samples, args.batch_size):
            current_batch = min(args.batch_size, args.samples - i)
            t_steps = get_sampling_steps(n_steps=args.steps, time_schedule=sc.time_schedule,
                P_mean=config.denoiser_p_mean, P_std=config.denoiser_p_std,
                device=device, dtype=torch.float32)
            z = torch.randn((current_batch, config.max_length, model.text_encoder_dim), device=device) * config.denoiser_noise_scale
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            latent = _generate_samples_single_batch(model=model, generator=generator,
                z=z, t_steps=t_steps, cond_seq=None, cond_seq_mask=None,
                config=config, sampling_config=sc, cfg_scale=1, self_cond_cfg_scale=3)
            ids = _dlm_decode_batch(z=latent, model=model, t_final_val=t_steps[-1].item(),
                config=config, self_cond_cfg_scale=3)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            ids = mask_after_eos(ids, tokenizer.eos_token_id, tokenizer.pad_token_id)
            for j, generated in enumerate(tokenizer.batch_decode(ids.cpu().tolist(), skip_special_tokens=True)):
                records.append(dict(id=i + j, generated=generated, inference_seconds=seconds / current_batch,
                                    batch_seconds=seconds, generation_batch_size=current_batch,
                                    peak_allocated_bytes=peak))
                if not args.quiet:
                    print(f"\nSample {i + j}: {seconds / current_batch:.2f}s amortized, peak allocated {peak / 2**20:.1f} MiB\n{generated}", flush=True)
            if args.quiet and ((i + current_batch) % 10 == 0 or i + current_batch == args.samples):
                print(f"Generated {i + current_batch}/{args.samples} samples", flush=True)
            with partial_samples.open("a", encoding="utf-8") as output:
                for record in records[-current_batch:]:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial_samples.replace(args.output / "samples.jsonl")
    metadata = dict(checkpoint_repo=repo, checkpoint_file=filename,
        checkpoint_snapshot=(quant_metadata.get("source") or {}).get("snapshot") if quant_metadata else Path(checkpoint_path).parent.name,
        seed=args.seed, reference_seed=args.reference_seed, samples=args.samples, steps=args.steps,
        max_length=config.max_length, batch_size=args.batch_size, sampling_method=sc.sampling_method,
        time_schedule=sc.time_schedule, sde_gamma=sc.sde_gamma, self_cond_cfg_scale=3,
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), precision=("TensorRT velocity engine / PyTorch floating decoder" if args.tensorrt_engine else ("FP32 weights, BF16 autocast" if quant_metadata is None else quant_metadata["backend"])),
        quantization=quant_metadata,
        tensorrt_engine=str(args.tensorrt_engine) if args.tensorrt_engine else None,
        timing_note="Synchronized sampling plus final token decoding; excludes loading and tokenizer. Per-sample time is batch time divided by batch size. First batch includes cold-start overhead.")
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
