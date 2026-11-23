"""Matched quality-only generation; evaluator runs in a fresh process."""
import argparse
import json
import hashlib
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from run import ROOT,write_json
from matched_core import load_model,apply_recipe,initial_noise,walk
from schedule import build_luts

RECIPES=['none','w8a8','fp8','int4_rtn_w4a16','int4_gptq_w4a16',
         'nvfp4_rtn_w4a16','nvfp4_gptq_w4a16','nvfp4_rtn_w4a4',
         'nvfp4_gptq_w4a4','nvfp4_gptq_mp16']

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['flm','fmlm'],required=True)
    p.add_argument('--recipe',choices=RECIPES,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--samples',type=int,default=1024)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    invocation_start=time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32=False
    a.output.mkdir(parents=True,exist_ok=True)
    config=dict(kind=a.kind,recipe=a.recipe,steps=a.steps,samples=a.samples,seed=1,batch_size=4)
    manifest=a.output/'run.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        assert all(old[k]==v for k,v in config.items()),'Output configuration mismatch'
    model=load_model(ROOT/f'.cache/models/{a.kind}-b-owt')
    calibration=None
    if 'gptq' in a.recipe:
        folder=ROOT/f'.cache/matched-v1/{a.kind}'
        assert (folder/'COMPLETE.json').exists()
        calibration=json.loads((folder/'calibration.json').read_text())
        assert calibration['kind']==a.kind
        for fmt in ('int4','nvfp4'):
            calibration[fmt]=torch.load(folder/f'{fmt}.pt',map_location='cpu',weights_only=True)
    config.update(layers=apply_recipe(model,a.recipe,calibration),gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__,simulation=True,calibration=f'.cache/matched-v1/{a.kind}')
    with (ROOT/f'.cache/models/{a.kind}-b-owt/model.safetensors').open('rb') as f:
        config['checkpoint_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    write_json(manifest,config)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'.cache/models/gpt2-large',local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':'[PAD]'})
    luts=build_luts(model.vocab_size)
    path=a.output/'samples.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    assert [r['id'] for r in rows]==list(range(len(rows)))
    assert len(rows)<=a.samples and (len(rows)%4==0 or len(rows)==a.samples)
    torch.cuda.synchronize()
    timing_path=a.output/'generation_timing.json'
    timing=json.loads(timing_path.read_text()) if timing_path.exists() else {'sessions':[]}
    session=dict(setup_seconds=time.perf_counter()-invocation_start,
                 resumed_at_sample=len(rows),batches=[],
                 note='CUDA-synchronized wall time; sampling includes noise creation and CPU token transfer. First batch includes warmup. Simulated QDQ, not native low-bit performance.')
    timing['sessions'].append(session)
    write_json(timing_path,timing)
    with path.open('a',encoding='utf-8') as f:
        for start in range(len(rows),a.samples,4):
            torch.cuda.synchronize()
            batch_start=time.perf_counter()
            ids=walk(model,a.kind,a.steps,initial_noise(model,1,start,min(4,a.samples-start)),luts)
            torch.cuda.synchronize()
            sampling_seconds=time.perf_counter()-batch_start
            output_start=time.perf_counter()
            for offset,tokens in enumerate(ids.tolist()):
                f.write(json.dumps(dict(id=start+offset,tokens=tokens,
                        generated=tokenizer.decode(tokens,skip_special_tokens=False)))+'\n')
            f.flush()
            session['batches'].append(dict(first_sample=start,samples=len(ids),
                sampling_seconds=sampling_seconds,decode_write_seconds=time.perf_counter()-output_start))
            batches=[b for s in timing['sessions'] for b in s['batches']]
            seconds=sum(b['sampling_seconds'] for b in batches)
            count=sum(b['samples'] for b in batches)
            timing.update(measured_samples=count,sampling_seconds=seconds,
                          samples_per_second=count/seconds,tokens_per_second=count*1024/seconds)
            session['elapsed_seconds']=time.perf_counter()-invocation_start
            write_json(timing_path,timing)
            print(f'{a.kind} {a.recipe} {a.steps}: {start+len(ids)}/{a.samples}',flush=True)
    session['elapsed_seconds']=time.perf_counter()-invocation_start
    session['status']='complete'
    write_json(timing_path,timing)

if __name__=='__main__': main()
