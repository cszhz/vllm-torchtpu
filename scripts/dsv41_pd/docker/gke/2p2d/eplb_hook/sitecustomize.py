"""Dump Dynamic EPLB's load windows (ds-d16.yaml experiments; active when EPLB_DUMP_DIR is set).

Must come BEFORE the image's src/ on PYTHONPATH (src has its own sitecustomize.py, which would shadow this one;
d16_launch.sh puts $EPLB_HOOK_PATH first); that one is then run from here (_chain).

With TPU_MOE_EPLB_DYNAMIC=1 every rank's expert_relayout.Controller snapshots the fused EP kernel's per-slot row
counts every TPU_MOE_EPLB_WINDOW_STEPS and solves a re-layout from them. This wraps Controller._launch_solve and
appends, for the newest window, each layer's rows per LOGICAL expert (expert_relayout.window_rows over the layout
live in that window) to $EPLB_DUMP_DIR/<host>-<pid>.pkl, one pickle record per window:

    {"t": time, "step": step, "rows": {(group, layer): float64[experts]}, "held": {(group, layer): [[expert ids]]}}

The counts are replicated sums (identical on every rank), so one file is enough; every engine process writes its
own. solve_agentx_layout.py turns the records into a static layout.
"""
import importlib.abc
import importlib.util
import os
import sys

_TARGET = "vllm_torchtpu.expert_relayout"


def _patch(mod):
    import pickle
    import socket
    import time

    # EPLB_CLEAN_FILL: step_phase() counts a decode step toward a load window only when EVERY rank runs >= CLEAN_FILL
    # (0.8) x max_num_seqs requests and fills >= CLEAN_FILL of its token bucket. The CI's DP16 decode runs 48 per rank
    # with max_num_seqs 48; the 2P1D's D runs ~7-12 per rank with 64, so no step is ever clean and Dynamic EPLB never
    # samples a window. step_phase reads the module global at call time.
    if os.environ.get("EPLB_CLEAN_FILL") and hasattr(mod, "CLEAN_FILL"):
        old, mod.CLEAN_FILL = mod.CLEAN_FILL, float(os.environ["EPLB_CLEAN_FILL"])
        print(f"eplb dump: CLEAN_FILL {old} -> {mod.CLEAN_FILL}", file=sys.stderr, flush=True)
    ctl = getattr(mod, "Controller", None)
    if ctl is None or getattr(ctl, "_eplb_dump_patched", False):
        return
    orig = ctl._launch_solve
    path = os.path.join(os.environ["EPLB_DUMP_DIR"], f"{socket.gethostname()}-{os.getpid()}.pkl")

    def _launch_solve(self, step, history, layouts, *args, **kwargs):
        try:
            if len(history) >= 2:
                a, b = history[-2], history[-1]
                rows, held = {}, {}
                for key, layout in layouts.items():
                    spec = self.groups.get(key[0])
                    if spec is None or key not in a or key not in b:
                        continue
                    delta = (b[key] - a[key]) & 0xFFFFFFFF
                    rows[key] = mod.window_rows(delta, layout, spec["experts"])
                    held[key] = [list(r) for r in layout.held]
                if rows:
                    with open(path, "ab") as f:
                        pickle.dump({"t": time.time(), "step": step, "rows": rows, "held": held}, f)
        except Exception as e:  # never disturb serving
            print(f"eplb dump: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return orig(self, step, history, layouts, *args, **kwargs)

    ctl._launch_solve = _launch_solve

    # EPLB_DUMP_EVERY=N: also record the CUMULATIVE per-slot counts every N steps for the whole run. Dynamic EPLB solves
    # from a few short windows and then freezes ("decode converged") -- 3 s of traffic in the 2P1D -- while the
    # kernel's accumulators keep counting. Only while the controller is idle (not staging a move); the read is the
    # same flush + snapshot its own trigger does. Records go to <host>-<pid>.cum.pkl:
    #   {"t", "step", "cum": {(group, layer): int64[physical slots]}, "held": {(group, layer): [[expert or -1]]},
    #    "experts": {group: n}}
    every = int(os.environ.get("EPLB_DUMP_EVERY", "0") or 0)
    if every > 0:
        orig_step = ctl.on_step
        cpath = path[:-4] + ".cum.pkl"

        owner = {}

        def is_owner():
            # The counts are replicated sums, the same in all 16 engine processes: one writer for the whole server
            # (the first to create the lock file), else ~1 GB per run.
            if "v" not in owner:
                try:
                    os.close(os.open(os.path.join(os.environ["EPLB_DUMP_DIR"], "cum.owner"),
                                     os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    owner["v"] = True
                except FileExistsError:
                    owner["v"] = False
            return owner["v"]

        def on_step(self, step, reduced, *args, **kwargs):
            out = orig_step(self, step, reduced, *args, **kwargs)
            try:
                idle = getattr(self, "state", None) == getattr(mod, "IDLE", object())
                if step % every == every - 1 and idle and is_owner():
                    # The readback is asynchronous and only refreshed when someone issues a read; the controller stops
                    # issuing once it froze, so without this every record repeats the pre-freeze counts (first E1c).
                    # Non-blocking: a copy queued behind the step about to be dispatched, adopted next step.
                    from vllm_torchtpu.layers.adapter import expert_load

                    expert_load.issue_now()
                if step % every == 0 and idle and is_owner():
                    import numpy as np
                    from vllm_torchtpu.layers.adapter import expert_load

                    expert_load.flush()       # adopts the read issued one step ago (the controller's own pattern)
                    snap = self.snapshot()
                    if snap:
                        rec = {"t": time.time(), "step": step,
                               "cum": {k: np.asarray(v, dtype=np.int64) for k, v in snap.items()},
                               "held": {k: [list(r) for r in L.held] for k, L in self.layouts.items()},
                               "experts": {g: spec["experts"] for g, spec in self.groups.items()}}
                        with open(cpath, "ab") as f:
                            pickle.dump(rec, f)
            except Exception as e:
                print(f"eplb dump (cum): {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return out

        ctl.on_step = on_step
        print(f"eplb dump: cumulative counts every {every} steps -> {cpath}", file=sys.stderr, flush=True)
    ctl._eplb_dump_patched = True
    print(f"eplb dump: patched {_TARGET}.Controller -> {path}", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        inner = spec.loader

        class _Loader(importlib.abc.Loader):
            def create_module(self, s):
                return inner.create_module(s)

            def exec_module(self, module):
                inner.exec_module(module)
                _patch(module)

        spec.loader = _Loader()
        return spec


def _chain():
    """Run the sitecustomize this file shadows (the image's src/sitecustomize.py: env defaults torch_tpu needs)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in sys.path:
        if not d or os.path.abspath(d) == here:
            continue
        f = os.path.join(d, "sitecustomize.py")
        if os.path.isfile(f):
            with open(f) as fh:
                exec(compile(fh.read(), f, "exec"), {"__name__": "_shadowed_sitecustomize", "__file__": f})
            return


if os.environ.get("EPLB_DUMP_DIR"):
    os.makedirs(os.environ["EPLB_DUMP_DIR"], exist_ok=True)
    sys.meta_path.insert(0, _Finder())
_chain()
