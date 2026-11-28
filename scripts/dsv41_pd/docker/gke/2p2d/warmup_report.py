#!/usr/bin/env python3
"""AgentX warmup summary per result directory: duration (last warmup request end), completion percentiles, TTFT,
and the P per-rank tail from the metrics llmd_agentx.sh scraped (who still runs requests when most ranks are idle).
  python3 warmup_report.py <result dir> ...
"""
import glob
import json
import os
import re
import sys


def v(r, k):
    x = r["metrics"].get(k)
    return x["value"] if isinstance(x, dict) else x


def pct(a, p):
    a = sorted(a)
    return a[int(p * (len(a) - 1))] if a else float("nan")


RUN = re.compile(r'^vllm:num_requests_running\{engine="(\d+)".*\} ([0-9.]+)', re.M)

for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"{d}/artifacts/profile_export.jsonl")]
    w = [r for r in rows if r["metadata"].get("benchmark_phase") == "warmup"]
    if not w:
        print(os.path.basename(d), "no warmup records")
        continue
    t0 = min(r["metadata"]["request_start_ns"] for r in w)
    ends = [(r["metadata"]["request_end_ns"] - t0) / 60e9 for r in w]
    ok = [r for r in w if v(r, "time_to_first_token")]
    tt = [v(r, "time_to_first_token") / 1e3 for r in ok]
    isl = sum(v(r, "input_sequence_length") or 0 for r in w)
    print(f"{os.path.basename(d)}: warmup n={len(w)} ok={len(ok)} {isl / 1e6:.0f}M tokens | done p50/p90/p99/last "
          f"{pct(ends, .5):.1f}/{pct(ends, .9):.1f}/{pct(ends, .99):.1f}/{max(ends):.1f} min | "
          f"TTFT p50/p90 {pct(tt, .5):.0f}/{pct(tt, .9):.0f} s")
    # P per-rank running over the warmup: when do the ranks go idle, and how many are still busy at the end
    t0s, last = t0 / 1e9, t0 / 1e9 + max(ends) * 60
    marks = []
    for f in sorted(glob.glob(f"{d}/metrics/p-*.prom")):
        ts = int(os.path.basename(f)[2:-5])
        if ts < t0s or ts > last + 30:
            continue
        run = [float(x) for _, x in RUN.findall(open(f).read())]
        if run:
            marks.append((ts, run))
    for frac in (0.25, 0.5, 0.75, 0.9):
        ts = t0s + frac * (last - t0s)
        near = min(marks, key=lambda m: abs(m[0] - ts)) if marks else None
        if near:
            run = near[1]
            print(f"    at {frac:>4.0%} of warmup: P ranks busy {sum(1 for x in run if x > 0)}/{len(run)}, "
                  f"running max/mean {max(run):.0f}/{sum(run) / len(run):.1f}")
