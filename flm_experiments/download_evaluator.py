"""Download pinned GPT-2 Large locally using resumable, verified HTTP ranges."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".cache/models/gpt2-large"
REPO = "openai-community/gpt2-large"
REVISION = "32b71b12589c2f8d625668d2335a01cac3249519"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "generation_config.json", "tokenizer_config.json",
                 "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors"]:
        meta = get_hf_file_metadata(hf_hub_url(REPO, name, revision=REVISION), token=False)
        target = DEST / name
        if target.exists() and target.stat().st_size == meta.size:
            if len(meta.etag) != 64 or hashlib.file_digest(target.open("rb"), "sha256").hexdigest() == meta.etag:
                print(f"Already downloaded: {name}", flush=True)
                continue
        partial = target.with_suffix(target.suffix + ".partial")
        if meta.size < 8 * 1024 * 1024:
            response = requests.get(meta.location, timeout=60)
            response.raise_for_status()
            partial.write_bytes(response.content)
        else:
            chunk = 8 * 1024 * 1024
            start_at = partial.stat().st_size if partial.exists() else 0
            start_at = (start_at // chunk) * chunk
            offsets = list(range(start_at, meta.size, chunk))

            def fetch(start):
                end = min(start + chunk, meta.size) - 1
                for attempt in range(4):
                    try:
                        response = requests.get(meta.location, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{meta.size}":
                            raise RuntimeError("Server did not honor requested byte range")
                        if len(response.content) != end - start + 1:
                            raise RuntimeError("Incomplete byte range")
                        return response.content
                    except (requests.RequestException, RuntimeError):
                        if attempt == 3:
                            raise
                        time.sleep(attempt + 1)

            with partial.open("r+b" if partial.exists() else "wb") as output, ThreadPoolExecutor(max_workers=4) as pool:
                output.truncate(start_at)
                output.seek(start_at)
                for group in range(0, len(offsets), 4):
                    for block in pool.map(fetch, offsets[group:group + 4]):
                        output.write(block)
                    output.flush()
                    print(f"{name}: {output.tell() / meta.size:.1%} ({output.tell() / 2**20:.0f} MiB)", flush=True)
        if partial.stat().st_size != meta.size:
            raise RuntimeError(f"File size mismatch: {name}")
        if len(meta.etag) == 64:
            with partial.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != meta.etag:
                raise RuntimeError(f"SHA-256 mismatch: {name}")
            print(f"Verified SHA-256 for {name}: {digest}", flush=True)
        partial.replace(target)
    (DEST / "download_manifest.json").write_text(json.dumps(dict(repo=REPO, revision=REVISION), indent=2))
    print(f"Evaluator ready: {DEST}", flush=True)


if __name__ == "__main__":
    main()
