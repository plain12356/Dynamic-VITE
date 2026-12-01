"""Molecular comparison with the original and the CCSD-ordered schedules (paper, Sec. IV G).

For each molecule: dynamic VITE (eps = 0.9) with both schedules, AVQITE and ADAPT-VQE with each schedule
as pool, ADAPT-VQE with the UCCSD pool, and the stronger baselines of run_strong_baselines.py (QEB and
UCCSD pools, TETRIS). Seeded ADAPT-type runs (--seeds) perturb the BFGS starting points by 1e-12.

    python scripts/run_molecules.py --systems lih_1.6 lih_3.0 h6_1.5
    python scripts/run_molecules.py --systems lih_1.6 lih_3.0 h6_1.5 --seeds 1 2 3 4 --only seeds
Writes results/molecules.json.
"""
from __future__ import annotations
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ[_v] = "1"
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "molecules.json")
JIT = 1e-12
KEEP = ("method", "n", "E0", "energy", "n_layers", "circuits", "layers", "wall", "by_kind", "by_kind_hist")


def task(spec):
    src, name, kind, p = spec
    if src == "main":
        import run_models as RM
        d = RM.task((name, kind, p))
    else:
        import run_strong_baselines as RSB
        d = RSB.task((name, kind, p))
    out = {k: d[k] for k in KEEP if k in d}
    out.update(src=src, system=name, kind=kind, params=p)
    return out


FULL = False          # --full: also the H6 runs skipped in versions 3-4 for their simulation time


def specs(name, seeds, only):
    sp = []
    if not only or "main" in only:
        for sched in (name, name + "_ccsd"):
            sp += [("main", sched, "dynamic", {"eps": 0.9}), ("main", sched, "avqite", {})]
            if not name.startswith("h6") or FULL:     # H6: ADAPT-VQE with the 160-layer schedule pool takes many hours
                sp += [("main", sched, "adapt", {})]
        cap = 120 if name.startswith("h6") else 40       # H6: 117 UCCSD operators
        sp += [("main", name, "adapt", {"pool": "uccsd", "max_ops": cap})]
        sp += [("strong", name, "adapt", {"pool": "qeb"}), ("strong", name, "adapt", {"pool": "qeb", "batch": "tetris"}),
               ("strong", name, "adapt", {"pool": "uccsd", "batch": "tetris"}), ("strong", name, "avqite", {"pool": "qeb"})]
    if seeds and (not only or "seeds" in only):
        for s in seeds:
            j = {"jitter": JIT, "seed": s}
            cap = 120 if name.startswith("h6") else 40
            sp += [("main", name, "adapt", dict({"pool": "uccsd", "max_ops": cap}, **j)),
                   ("strong", name, "adapt", dict({"pool": "uccsd", "batch": "tetris"}, **j)),
                   ("main", name + "_ccsd", "adapt", dict(j))]
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[])
    ap.add_argument("--only", nargs="*", default=None, help="main and/or seeds")
    ap.add_argument("--full", action="store_true", help="include the H6 ADAPT-VQE runs with the schedule pools")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    global FULL
    FULL = a.full
    res = json.load(open(a.out)) if os.path.exists(a.out) else []
    key = lambda s: (s[0], s[1], s[2], json.dumps(s[3], sort_keys=True))
    done = {(d["src"], d["system"], d["kind"], json.dumps(d["params"], sort_keys=True)) for d in res}
    todo = [s for n in a.systems for s in specs(n, a.seeds, a.only) if key(s) not in done]
    print(f"{len(todo)} runs to do", flush=True)
    with Pool(a.workers) as p:
        for d in p.imap_unordered(task, todo, chunksize=1):
            res.append(d)
            json.dump(res, open(a.out, "w"))
            print(f"  {d['system']} {d['src']} {d['kind']} {d['params']}: done ({d['wall']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
