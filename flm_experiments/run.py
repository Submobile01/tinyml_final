"""Inference-only FLM baseline and simulated PTQ experiments.

Uses upstream DIT and Euler sampler, FP32 state/weights, BF16 transformer compute.
Quantized weights are dequantized for compute: these are QUALITY experiments.
"""
import argparse
import gc
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'flm'))
from models.dit import DIT
from schedule import build_luts, alpha_to_gamma


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding='utf-8')


def qdq(x, bits, group=0):
    """Symmetric RTN. Weight INT8 per output channel; INT4 groups on input axis."""
    shape = x.shape
    y = x.float()
    if group:
        if shape[-1] % group:
            raise ValueError(f'{shape} is not divisible by group size {group}')
        y = y.reshape(*shape[:-1], -1, group)
    limit = 2 ** (bits - 1) - 1
    scale = y.abs().amax(-1, keepdim=True).clamp_min(1e-12) / limit
    return ((y / scale).round().clamp(-limit, limit) * scale).reshape(shape).to(x.dtype)


def fp8_qdq(x):
    """E4M3FN with dynamic per-tensor absmax scaling; simulated FP8 compute."""
    scale = x.float().abs().amax().clamp_min(1e-12) / 448.
    return ((x.float()/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale).to(x.dtype)


def quantize(model, method, keep=()):
    records = []
    if method == 'none':
        return records
    bits = 8 if method in ('w8a16', 'w8a8','fp8') else 4
    for name, layer in model.named_modules():
        # Study the same 48 transformer linear modules; vocabulary/conditioning
        # stay floating point in this first controlled ablation.
        if not (name.startswith('blocks.') and isinstance(layer, torch.nn.Linear)
                and 'adaLN' not in name):
            continue
        layer_bits = 8 if name in keep else bits
        with torch.no_grad():
            layer.weight.copy_(fp8_qdq(layer.weight) if method=='fp8' else
                               qdq(layer.weight, layer_bits, 128 if layer_bits == 4 else 0))
        if method == 'w8a8':
            layer.register_forward_pre_hook(lambda m, args: (qdq(args[0], 8),))
        if method == 'fp8':
            layer.register_forward_pre_hook(lambda m, args: (fp8_qdq(args[0]),))
        records.append({'name': name, 'weight_bits': layer_bits,
                        'activation_bits': 8 if method in ('w8a8','fp8') else 16,
                        'format':'E4M3FN' if method=='fp8' else 'symmetric_integer'})
    return records


def load_model(checkpoint):
    folder = Path(checkpoint)
    cfg = json.loads((folder / 'config.json').read_text())
    model = DIT(cfg['config'], vocab_size=cfg['vocab_size'])
    model.load_state_dict(load_file(str(folder / 'model.safetensors')), strict=True)
    return model.eval().requires_grad_(False).cuda()


def probabilities(model, z, tau):
    logits = model(z, tau, use_jvp_attn=True)
    # Match FLMBase._process_model_output including BF16 softcap/log-softmax.
    return (30.0 * torch.tanh(logits / 30.0)).log_softmax(-1).exp()


@torch.inference_mode()
def sample(model, steps, seed, sample_id, lut, length=1024, trace=None, batch_size=1):
    device = next(model.parameters()).device
    initial=[]
    for offset in range(batch_size):
        rng = torch.Generator(device=device).manual_seed(seed + sample_id + offset)
        initial.append(torch.randn((1, length, model.vocab_size), generator=rng, device=device))
    z = initial[0] if batch_size==1 else torch.cat(initial)
    del initial
    taus = torch.linspace(0, 1, steps + 1, device=device)
    times = alpha_to_gamma(taus, lut)
    for i in range(steps):
        probs = probabilities(model, z, taus[i:i+1].expand(batch_size))
        if trace is not None:
            trace(i, z, probs, taus[i:i+1], times[i], times[i+1])
        if i == steps - 1:
            return probs.argmax(-1).cpu()
        velocity = (probs - z) / (1 - times[i] + 1e-5)
        z = z + (times[i+1] - times[i]) * velocity


@torch.inference_mode()
def evaluate(folder, evaluator):
    folder = Path(folder)
    records = [json.loads(s) for s in (folder/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(evaluator, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(evaluator, torch_dtype=torch.float32,
                                                local_files_only=True).cuda().eval()
    nll, count, entropies, per_sample = 0., 0, [], []
    for row in records:
        enc = tokenizer(row['generated'], return_tensors='pt', truncation=True, max_length=1024)
        ids = enc['input_ids'].cuda()
        if ids.shape[1] < 2:
            raise ValueError(f'Sample {row["id"]} has fewer than two evaluator tokens')
        logits = model(ids, attention_mask=enc['attention_mask'].cuda()).logits
        losses = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction='none')
        eos = ids == tokenizer.eos_token_id
        valid = ((eos.cumsum(-1) == 1) | (~eos))[:, 1:]
        total, number = (losses * valid).sum().item(), valid.sum().item()
        nll += total
        count += number
        _, counts = torch.tensor(row['tokens']).unique(return_counts=True)
        entropy = torch.special.entr(counts.float()/counts.sum()).sum().item()
        entropies.append(entropy)
        per_sample.append({'id': row['id'], 'nll_sum': total, 'token_count': number, 'entropy': entropy})
    result = {'samples': len(records), 'ppl': math.exp(nll/count), 'mean_entropy': float(np.mean(entropies)),
              'evaluator': str(evaluator), 'evaluator_dtype': 'float32', 'per_sample': per_sample}
    write_json(folder/'metrics.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'per_sample'}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=str(ROOT/'.cache/models/flm-b-owt'))
    p.add_argument('--evaluator', default=str(ROOT/'.cache/models/gpt2-large'))
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--method', choices=['none','w8a16','w8a8','w4a16','fp8'], default='none')
    p.add_argument('--keep', nargs='*', default=[])
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.eval_only:
        evaluate(args.output, args.evaluator)
        return
    if args.steps < 1 or args.samples < 1 or args.batch_size < 1:
        p.error('steps, samples and batch size must be positive')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    completed = 0
    previous_elapsed = 0.
    previous_peak = 0.
    if (out/'samples.jsonl').exists():
        if not args.resume:
            raise FileExistsError(f'Refusing to overwrite {out}/samples.jsonl; use --resume')
        old = json.loads((out/'run.json').read_text())
        for key in ('steps','samples','seed','method','keep','checkpoint'):
            if old[key] != getattr(args,key):
                raise ValueError(f'Resume configuration mismatch: {key}')
        if old.get('batch_size',1)!=args.batch_size:
            raise ValueError('Resume configuration mismatch: batch_size')
        rows = [json.loads(line) for line in (out/'samples.jsonl').read_text().splitlines()]
        if [row['id'] for row in rows] != list(range(len(rows))):
            raise ValueError('Invalid sample IDs in partial run')
        completed = len(rows)
        previous_elapsed = old.get('elapsed_seconds',0.)
        previous_peak = old.get('peak_allocated_gib',0.)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(args.checkpoint)
    layers = quantize(model, args.method, args.keep)
    lut, _ = build_luts(model.vocab_size)
    tokenizer = AutoTokenizer.from_pretrained(args.evaluator, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':'[PAD]'})
    manifest = dict(vars(args), torch=torch.__version__, python=platform.python_version(),
                    gpu=torch.cuda.get_device_name(), quantized_layers=layers,
                    weight_dtype='float32', transformer_compute='bfloat16', state_dtype='float32',
                    attention='upstream custom softcap=50', quantization_backend='simulated QDQ',
                    sampler='upstream Euler, uniform tau, LUT time transform, final denoise',
                    seed_policy='Independent CUDA generator seed + sample ID; concatenate into batches',
                    checkpoint_sha256=hashlib.file_digest(open(Path(args.checkpoint)/'model.safetensors','rb'),'sha256').hexdigest())
    write_json(out/'run.json',manifest)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with (out/'samples.jsonl').open('a' if args.resume else 'w',encoding='utf-8') as f:
        for j in range(completed,args.samples,args.batch_size):
            batch=sample(model,args.steps,args.seed,j,lut,batch_size=min(args.batch_size,args.samples-j)).tolist()
            for offset,tokens in enumerate(batch):
                f.write(json.dumps({'id':j+offset,'tokens':tokens,'generated':tokenizer.decode(tokens,skip_special_tokens=False)})+'\n')
            f.flush()
            manifest.update(completed_samples=j+len(batch), elapsed_seconds=previous_elapsed+time.perf_counter()-start,
                            peak_allocated_gib=max(previous_peak,torch.cuda.max_memory_allocated()/2**30))
            write_json(out/'run.json',manifest)
            print(f'{args.method} steps={args.steps} sample={j+len(batch)}/{args.samples} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    torch.cuda.synchronize()
    manifest.update(elapsed_seconds=previous_elapsed+time.perf_counter()-start,
                    peak_allocated_gib=max(previous_peak,torch.cuda.max_memory_allocated()/2**30),
                    timing_note='Includes first-use overhead; not a deployment benchmark', status='complete')
    write_json(out/'run.json',manifest)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if args.evaluate:
        evaluate(out,args.evaluator)


if __name__ == '__main__':
    main()
