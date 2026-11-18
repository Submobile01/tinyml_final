"""Job 008: tidy the results folder.

1. Sample files of tags containing ':' (e.g. 'deploy:BF16') were written by Windows into
   alternate data streams of files named 'deploy' / 'real'. Copy each stream to a normal file
   ('deploy_BF16_s1.pt') and remove the stream-holding files.
2. Write results/evals_summary.csv (one row per Gen PPL evaluation, opens in Excel)."""
import csv
import json
import os

from fq.common import RESULTS, log

samples = RESULTS / "samples"
rows = [json.loads(l) for l in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
copied, holders = 0, set()
for r in rows:
    tag, steps = r["tag"], r["steps"]
    if ":" not in tag:
        continue
    holders.add(tag.split(":")[0])
    for ext in (f"_s{steps}.pt", f"_s{steps}_examples.txt"):
        src = os.path.join(str(samples), f"{tag}{ext}")
        dst = samples / f"{tag.replace(':', '_')}{ext}"
        try:
            with open(src, "rb") as f:
                data = f.read()
            dst.write_bytes(data)
            copied += 1
        except OSError as e:
            log(f"skip {src}: {e}")
for h in holders:
    p = samples / h
    if p.exists() and p.is_file():
        p.unlink()
log(f"copied {copied} sample files out of alternate data streams; removed {sorted(holders)}")

keys = ["tag", "steps", "gen_ppl", "entropy", "n", "seed", "batch", "mode", "attn", "simulated",
        "real_kernels", "gptq", "size_mb", "weight_mib", "embed_mib", "compression_vs_bf16",
        "ms_per_sample", "peak_mem_gb", "desc"]
with open(RESULTS / "evals_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
log(f"wrote evals_summary.csv ({len(rows)} rows)")
log("FINALIZE_DONE")
