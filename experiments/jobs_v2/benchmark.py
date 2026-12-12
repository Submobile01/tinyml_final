"""Reproduce Section 5 from the experiments directory.

  python jobs_v2/benchmark.py bf16       # RTX 4090, FQ_ROOT and FLM_ROOT
  python jobs_v2/benchmark.py blackwell  # RTX PRO 4500, FQ_ROOT with DC+AWQ3+SYM built

Timing uses batch 32 throughout. Each Blackwell timing round starts independent
processes for the two models. The quality pair is evaluated once, separately.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

WORKER = Path(__file__).resolve().with_name("v2_efficiency.py")


def run(path, *args):
    subprocess.run([sys.executable, str(WORKER), str(path), *args], check=True)
    return json.loads(path.read_text(encoding="utf-8"))


def blackwell(path):
    bf16 = "fmlm-bf16"
    fp4 = "fmlm-nvfp4-cs"
    rounds = {bf16: [], fp4: []}
    # Preserve the per-round order of the two reported configurations.
    for order in [(fp4, bf16), (bf16, fp4), (bf16, fp4)]:
        for config in order:
            (row,) = run(path, config)
            rounds[config].append(row)

    rows = []
    for candidates in rounds.values():
        candidates.sort(key=lambda row: row["ms_per_sample"])
        median = candidates[1]
        median["isolated_ms_per_sample"] = [row["ms_per_sample"] for row in candidates]
        rows.append(median)
    rows.extend(run(path, fp4, bf16, "--quality"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile", choices=["bf16", "blackwell"])
    args = parser.parse_args()
    root = Path(os.environ.get("FQ_ROOT", WORKER.parents[1]))
    out = root / "results" / "efficiency" / f"{args.profile}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "measurements.json"
        if args.profile == "bf16":
            rows = run(path, "fmlm-bf16", "flm-bf16")
        else:
            rows = blackwell(path)
        path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        path.replace(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
