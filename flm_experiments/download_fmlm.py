"""Fetch and checksum the official FMLM checkpoint, pinning configuration to it."""
import hashlib
import json
import subprocess
from pathlib import Path
from huggingface_hub import get_hf_file_metadata, hf_hub_url

ROOT=Path(__file__).resolve().parents[1]

def main():
    repo='david3684/FMLM-B-OWT'
    meta=get_hf_file_metadata(hf_hub_url(repo,'model.safetensors'),token=False)
    folder=ROOT/'.cache/models/fmlm-b-owt'
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('model.safetensors','config.json','README.md'):
        path=folder/name
        valid=False
        if name=='model.safetensors' and path.exists():
            with path.open('rb') as f:
                valid=hashlib.file_digest(f,'sha256').hexdigest()==meta.etag
        if not valid:
            subprocess.run(['curl','--fail','--location','--retry','3','--output',str(path),
                            hf_hub_url(repo,name,revision=meta.commit_hash)],check=True)
    with (folder/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta.etag
    (folder/'download_manifest.json').write_text(json.dumps(dict(repo=repo,revision=meta.commit_hash,sha256=meta.etag),indent=2))
    cfg=json.loads((folder/'config.json').read_text())
    print(json.dumps(dict(revision=meta.commit_hash,sha256=meta.etag,algo=cfg['config']['algo'],sampling=cfg['config']['sampling']),indent=2))

if __name__=='__main__':
    main()
