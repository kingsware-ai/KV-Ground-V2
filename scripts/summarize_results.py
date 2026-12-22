# Mean and sample std of ScreenSpot-Pro accuracy per tier, over repeated runs.
# usage: python scripts/summarize_results.py <dir> [<dir> ...]
# Finds every */results.json below the given folders; the tier and run come from the folder name (..._t4_r2).
import json
import re
import statistics
import sys
from pathlib import Path

runs = {}
for root in sys.argv[1:] or ["results"]:
    for f in sorted(Path(root).rglob("results.json")):
        m = re.search(r"(t\d)_r(\d+)$", f.parent.name)
        if not m:
            continue
        o = json.load(open(f))["metrics"]["overall"]
        runs.setdefault(m.group(1), []).append((int(m.group(2)), 100 * o["action_acc"], o["num_correct_action"], o["num_total"]))

print(f"{'tier':<5} {'n':>2}  {'mean':>6}  {'std':>5}  runs (accuracy, correct / total)")
for tier in sorted(runs, reverse=True):
    r = sorted(runs[tier])
    acc = [a for _, a, _, _ in r]
    std = f"{statistics.stdev(acc):5.2f}" if len(acc) > 1 else f"{'-':>5}"   # sample std needs 2+ runs
    detail = ", ".join(f"r{k} {a:.2f} ({c}/{n})" for k, a, c, n in r)
    print(f"{tier:<5} {len(acc):>2}  {statistics.mean(acc):6.2f}  {std}  {detail}")
