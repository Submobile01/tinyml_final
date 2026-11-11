"""Download the smoke-test checkpoint in bounded HTTP ranges and verify SHA-256."""
import hashlib
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url


def main():
    repo = "embedded-language-flows/ELF-B-owt-torch"
    url = hf_hub_url(repo, "checkpoint_95085")
    meta = get_hf_file_metadata(url)
    target = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "blobs" / meta.etag
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".chunked")
    chunk_size = 8 * 1024 * 1024
    offsets = list(range(0, meta.size, chunk_size))

    def fetch(start):
        end = min(start + chunk_size, meta.size) - 1
        response = requests.get(meta.location, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
        response.raise_for_status()
        expected = f"bytes {start}-{end}/{meta.size}"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            raise RuntimeError(f"Server did not honor range {expected}")
        if len(response.content) != end - start + 1:
            raise RuntimeError("Incomplete download range")
        return response.content

    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool, partial.open("wb") as output:
        for index, block in enumerate(pool.map(fetch, offsets)):
            output.write(block)
            digest.update(block)
            print(f"Downloaded {index + 1}/{len(offsets)} chunks", flush=True)
    if digest.hexdigest() != meta.etag:
        raise RuntimeError("Checkpoint SHA-256 mismatch")
    partial.replace(target)
    print(f"Verified checkpoint SHA-256: {meta.etag}", flush=True)


if __name__ == "__main__":
    main()
