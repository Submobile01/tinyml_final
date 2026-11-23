"""Timing-only repeat with wall/CUDA spans and sample parity against a saved comparison."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import torch
from compare_quantization import (ROOT, make_model, AutoTokenizer, load_config_from_yaml,
    load_sampling_configs, get_sampling_steps, _generate_samples_single_batch,
    _dlm_decode_batch, mask_after_eos)
from utils.tensorrt_backend import TensorRTVelocity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engines", type=Path, required=True)
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=8)
    args = p.parse_args()
    args.engines, args.comparison = args.engines.resolve(), args.comparison.resolve()
    if not 1 <= args.repeats <= 16:
        p.error("repeats must be between 1 and 16")
    validation = json.loads((args.engines / "validation.json").read_text())
    if not validation["passed"]:
        raise RuntimeError("Engine reference validation failed")
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cfg = load_config_from_yaml("src/configs/training_configs/train_owt_ELF-B.yml")
    cfg.use_bf16 = True
    sc = load_sampling_configs(cfg.sampling_configs_path)[0]
    tok = AutoTokenizer.from_pretrained("t5-small", local_files_only=True)
    base = make_model(cfg, tok)
    base.load_state_dict(torch.load(args.comparison / "checkpoints/fp.pt", mmap=True, weights_only=True)["state_dict"])
    base.cuda()
    models = dict(fp=base, trt_fp=TensorRTVelocity(base, args.engines / "fp.engine"),
                  trt_int8=TensorRTVelocity(base, args.engines / "int8.engine"))
    expected = {name: {r["seed"]:r["generated"] for r in map(json.loads,
        (args.comparison / name / "samples.jsonl").read_text(encoding="utf-8").splitlines())} for name in models}

    def inputs(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        steps = get_sampling_steps(32, sc.time_schedule, cfg.denoiser_p_mean, cfg.denoiser_p_std, device="cuda")
        z = torch.randn(1, 1024, 512, device="cuda") * cfg.denoiser_noise_scale
        return steps, z, torch.cuda.get_rng_state(), torch.Generator().manual_seed(seed)

    def run(model, data):
        steps, z, rng, generator = data
        torch.cuda.set_rng_state(rng)
        state = _generate_samples_single_batch(model, generator, z.clone(), steps, None, None, cfg, sc, 1, 3)
        return _dlm_decode_batch(state, model, steps[-1].item(), cfg, 3)

    rows = []
    names = list(models)
    with torch.inference_mode():
        for name, model in models.items():
            for seed in (900001, 900002, 900003):
                run(model, inputs(seed))
            torch.cuda.synchronize()
            print(f"Warmed {name}", flush=True)
        for i in range(args.repeats):
            seed = 4200 + i
            data = inputs(seed)
            for name in names[i % 3:] + names[:i % 3]:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize()
                timestamp = time.time()
                before = time.perf_counter()
                start.record()
                ids = run(models[name], data)
                end.record()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - before
                ids = mask_after_eos(ids, tok.eos_token_id, tok.pad_token_id)
                text = tok.decode(ids[0].cpu().tolist(), skip_special_tokens=True)
                if text != expected[name][seed]:
                    raise RuntimeError(f"Sample parity failed: {name} seed {seed}")
                row = dict(mode=name, seed=seed, timestamp=timestamp, wall_seconds=seconds,
                           cuda_stream_span_seconds=start.elapsed_time(end)/1000, sample_matches=True)
                rows.append(row)
                print(json.dumps(row), flush=True)
    summary = {name: dict(median_seconds=statistics.median(r["wall_seconds"] for r in rows if r["mode"]==name),
        min_seconds=min(r["wall_seconds"] for r in rows if r["mode"]==name),
        max_seconds=max(r["wall_seconds"] for r in rows if r["mode"]==name)) for name in names}
    result = dict(rows=rows, summary=summary, gpu=torch.cuda.get_device_name(), warmup_seeds=[900001,900002,900003],
        note="Timing-only repeat after an unexplained 908-second stall in the original comparison. No discarded observations. CUDA stream spans include idle gaps. Sampling plus shared PyTorch decoding; excludes setup/tokenization. All outputs match the original comparison.")
    (args.comparison / "timing_repeat.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
