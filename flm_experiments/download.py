"""Download the official FLM checkpoint in verified bounded HTTP ranges."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url

ROOT = Path(__file__).resolve().parents[1]
REPO = 'david3684/FLM-B-OWT'

def main():
    target = ROOT/'.cache/models/flm-b-owt'
    target.mkdir(parents=True, exist_ok=True)
    meta = get_hf_file_metadata(hf_hub_url(REPO, 'model.safetensors'), token=False)
    chunk = 8*1024**2
    starts = list(range(0, meta.size, chunk))
    def fetch(start):
        end = min(start+chunk, meta.size)-1
        for attempt in range(4):
            try:
                r = requests.get(meta.location, headers={'Range':f'bytes={start}-{end}'},timeout=45)
                r.raise_for_status()
                assert r.status_code == 206 and r.headers.get('Content-Range') == f'bytes {start}-{end}/{meta.size}'
                assert len(r.content) == end-start+1
                return r.content
            except (requests.RequestException, AssertionError):
                if attempt == 3:
                    raise
                time.sleep(attempt+1)
    digest = hashlib.sha256()
    partial = target/'model.safetensors.chunked'
    with ThreadPoolExecutor(max_workers=4) as pool, partial.open('wb') as f:
        for i, block in enumerate(pool.map(fetch,starts)):
            f.write(block)
            digest.update(block)
            print(f'{i+1}/{len(starts)} chunks',flush=True)
    if digest.hexdigest() != meta.etag:
        raise ValueError('Checkpoint SHA-256 mismatch')
    partial.replace(target/'model.safetensors')
    for name in ('config.json','README.md'):
        r=requests.get(hf_hub_url(REPO,name,revision=meta.commit_hash),timeout=45)
        r.raise_for_status()
        (target/name).write_bytes(r.content)
    (target/'download_manifest.json').write_text(json.dumps({'repo':REPO,'revision':meta.commit_hash,'sha256':meta.etag},indent=2))

if __name__ == '__main__':
    main()
