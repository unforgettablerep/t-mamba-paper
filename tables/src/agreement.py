"""Compares the benchmark on the GPU with the earlier runs of the same model and seeds on CPUs, which are in the history of this repository -> results/cpu/agreement.json

    python3 tables/src/agreement.py [COMMIT]          (default: the last commit whose results/benchmark.jsonl comes from CPUs)
"""
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
COMMIT = sys.argv[1] if len(sys.argv) > 1 else "00fe77b"

key = lambda r: (r["data"], r["pred_len"], r["seed"])
rows = lambda text: {key(r): r for r in map(json.loads, text.splitlines()) if r["model"] == "T-Mamba"}
cpu = rows(subprocess.run(["git", "-C", ROOT, "show", f"{COMMIT}:results/benchmark.jsonl"], check=True, capture_output=True, text=True).stdout)
gpu = rows(open(os.path.join(ROOT, "results", "benchmark.jsonl")).read())
both = sorted(set(cpu) & set(gpu))
out = dict(commit=COMMIT, runs=len(both), sets=sorted({k[0] for k in both}))
for m in ("mse", "mae"):                                                  # change in %, GPU against CPU
    change = [100 * (gpu[k][m] / cpu[k][m] - 1) for k in both]
    out[m] = dict(mean=round(statistics.mean(change), 4), mean_size=round(statistics.mean(map(abs, change)), 4), largest=round(max(map(abs, change)), 4))
json.dump(out, open(os.path.join(ROOT, "results", "cpu", "agreement.json"), "w"), indent=1)
print(out)
