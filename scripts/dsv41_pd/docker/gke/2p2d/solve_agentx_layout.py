#!/usr/bin/env python3
"""Static expert layout for the 2P1D's DP16/EP16 D from AgentX load windows.

eplb_hook/sitecustomize.py records, during a Dynamic EPLB run, each window's rows per logical expert and layer. This
turns them into the routing-tap input of the image's scripts/dsv41_bench/expert_layout/solve_layout.py (the solver the
shipped dsv41_flash_dp16_c768 layout came from) and runs it, then check_layout.py for the new layout and for c768 on
the same windows:

    python3 solve_agentx_layout.py --dump /zzlfs/temu/gke-dsv41-cache/eplb-dump/dynamic-relaxed \
        --out /zzlfs/temu/gke-dsv41-cache/eplb-dump/layouts/dsv41_flash_dp16_agentx_c1024.json

Rows: preferably from the EPLB_DUMP_EVERY records (*.cum.pkl: cumulative per-slot counts over the whole run, intervals
with a layout change skipped); else from the windows Dynamic EPLB solved on (*.pkl: only until it freezes). Rows per
interval / steps in it = mean rows per step (the tap's unit), as one source rank. The counts are replicated sums, identical in every
engine process, so the file with the most records is used.
Run with the image's venv (needs torch): the D pod's d-shim container has it (see run in exp_series.sh).
"""
import argparse
import glob
import os
import pickle
import subprocess
import sys

import numpy as np

TOOLS = "/opt/vllm-torchtpu/scripts/dsv41_bench/expert_layout"


def records(path):
    out = []
    with open(path, "rb") as f:
        while True:
            try:
                out.append(pickle.load(f))
            except EOFError:
                return out


def from_cumulative(cum):
    """EPLB_DUMP_EVERY records (cumulative per-slot counts + the live layout) -> per-interval rows per logical expert,
    in the shape of the window records. An interval whose layout changed (Dynamic EPLB moved experts) is skipped."""
    out = []
    for x, y in zip(cum[:-1], cum[1:]):
        if x["held"] != y["held"]:
            continue
        rows = {}
        for key, c in y["cum"].items():
            if key not in x["cum"] or key not in y["held"]:
                continue
            delta = (c - x["cum"][key]) & 0xFFFFFFFF
            owner = np.asarray([e for r in y["held"][key] for e in r])
            n = min(len(owner), len(delta))
            r = np.zeros(y["experts"][key[0]], dtype=np.float64)
            m = owner[:n] >= 0
            np.add.at(r, owner[:n][m], delta[:n][m].astype(np.float64))
            rows[key] = r
        out.append({"step": y["step"], "rows": rows, "_prev": x["step"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--slots", type=int, default=25)
    ap.add_argument("--draft-slots", type=int, default=9)
    ap.add_argument("--baseline", default="dsv41_flash_dp16_c768")
    a = ap.parse_args()

    cum = sorted(glob.glob(os.path.join(a.dump, "*.cum.pkl")), key=os.path.getsize)
    files = cum or sorted(glob.glob(os.path.join(a.dump, "*.pkl")), key=os.path.getsize)
    if not files:
        sys.exit(f"no records under {a.dump}")
    recs = records(files[-1])
    if cum:
        recs = from_cumulative(recs)
    print(f"{files[-1]}: {len(recs)} windows ({len(files)} files)")
    if len(recs) < 3:
        sys.exit("too few windows")
    groups = {}
    for g in ("target", "draft"):
        lids = sorted({k[1] for r in recs for k in r["rows"] if k[0] == g})
        groups[g] = lids
    tgt, dft = groups["target"], groups["draft"]
    steps = []
    t_rows, d_rows = [], []
    prev = None
    for r in recs:
        if "_prev" in r:                     # cumulative intervals carry their own start step
            prev = r["_prev"]
        n = (r["step"] - prev) if prev is not None else None
        prev = r["step"]
        if not n or n <= 0:
            continue
        if not all(("target", l) in r["rows"] for l in tgt):
            continue
        steps.append(n)
        t_rows.append([r["rows"][("target", l)] / n for l in tgt])
        if dft and all(("draft", l) in r["rows"] for l in dft):
            d_rows.append([r["rows"][("draft", l)] / n for l in dft])
    t = np.asarray(t_rows)[:, :, None, :]          # [windows, layers, 1 source, experts]
    npz = os.path.splitext(a.out)[0] + ".routing.npz"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    arrays = {"counts": np.rint(t).astype(np.int64), "layers": np.asarray(tgt)}
    if len(d_rows) == len(t_rows):
        arrays["draft_counts"] = np.rint(np.asarray(d_rows)[:, :, None, :]).astype(np.int64)
        arrays["draft_layers"] = np.asarray(dft)
    np.savez(npz, **arrays)
    print(f"{npz}: {t.shape[0]} windows of {int(np.median(steps))} steps (median), target layers {tgt[0]}..{tgt[-1]} "
          f"({len(tgt)}), draft {dft}, mean rows/step/layer {t.sum(-1).mean():.0f}")
    solve = [sys.executable, f"{TOOLS}/solve_layout.py", "--routing", npz, "--shards", str(a.shards),
             "--slots", str(a.slots), "--name", os.path.splitext(os.path.basename(a.out))[0], "--out", a.out]
    if "draft_counts" in arrays:
        solve += ["--draft-slots", str(a.draft_slots)]
    subprocess.run(solve, check=True)
    for layout in (a.out, a.baseline):
        print(f"--- check_layout {layout} on the AgentX windows")
        subprocess.run([sys.executable, f"{TOOLS}/check_layout.py", layout if os.path.exists(layout) else
                        f"/opt/vllm-torchtpu/src/vllm_torchtpu/expert_placements/{layout}.json", "--routing", npz],
                       check=True)


if __name__ == "__main__":
    main()
