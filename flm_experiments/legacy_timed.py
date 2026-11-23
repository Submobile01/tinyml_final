"""Time the original runner without changing its numerical implementation."""
import json
import sys
import time
from pathlib import Path
import torch
import run as original

def main():
    out=Path(sys.argv[sys.argv.index('--output')+1])
    out.mkdir(parents=True,exist_ok=True)
    phase='evaluation' if '--eval-only' in sys.argv else 'generation'
    timing=dict(phase=phase,batches=[],status='running',
        note='CUDA-synchronized sampling includes initial noise and CPU token transfer. First batch includes warmup. QDQ simulation, not native low-bit performance.')
    path=out/f'{phase}_timing.json'
    if path.exists(): raise FileExistsError(f'Refusing to overwrite timing: {path}')
    started=time.perf_counter()
    sampler=original.sample
    def timed_sample(*args,**kwargs):
        torch.cuda.synchronize()
        before=time.perf_counter()
        if not timing['batches']: timing['setup_seconds']=before-started
        result=sampler(*args,**kwargs)
        torch.cuda.synchronize()
        timing['batches'].append(dict(first_sample=args[3],samples=len(result),
                                     seconds=time.perf_counter()-before))
        path.write_text(json.dumps(timing,indent=2))
        return result
    original.sample=timed_sample
    try:
        original.main()
        torch.cuda.synchronize()
        timing['status']='complete'
    finally:
        original.sample=sampler
        timing['wall_seconds']=time.perf_counter()-started
        if torch.cuda.is_initialized():
            timing['gpu']=torch.cuda.get_device_name()
            timing['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        if timing['batches']:
            seconds=sum(b['seconds'] for b in timing['batches'])
            samples=sum(b['samples'] for b in timing['batches'])
            timing.update(sampling_seconds=seconds,measured_samples=samples,
                          samples_per_second=samples/seconds,tokens_per_second=samples*1024/seconds)
        path.write_text(json.dumps(timing,indent=2))

if __name__=='__main__': main()
