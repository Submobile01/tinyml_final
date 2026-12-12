"""Fetch the checkpoint, tokenizer and evaluator at the recorded snapshot revisions."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import snapshot_download


TOKENIZER = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
SNAPSHOTS = {
    "david3684/FMLM-B-OWT": (
        "483ea1b38bba56632cd40dc5a3c70a2340bb4946", ["config.json", "model.safetensors"]
    ),
    "openai-community/gpt2": ("607a30d783dfa663caf39e06633721c8d4cfcd7e", TOKENIZER),
    "openai-community/gpt2-large": (
        "32b71b12589c2f8d625668d2335a01cac3249519",
        [*TOKENIZER, "generation_config.json", "model.safetensors"],
    ),
}


def main():
    root = Path(os.environ.get("FQ_ROOT", Path(__file__).resolve().parent))
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    paths = {}
    for repo, (revision, files) in SNAPSHOTS.items():
        print(f"Fetching {repo} at {revision}")
        paths[repo] = str(snapshot_download(repo, revision=revision, allow_patterns=files))

    target = results / "paths.json"
    with NamedTemporaryFile("w", dir=results, encoding="utf-8", delete=False) as stream:
        json.dump(paths, stream, indent=2)
    Path(stream.name).replace(target)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
