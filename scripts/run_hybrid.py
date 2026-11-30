"""Hybrid growth tests: schedule-ordered growth with selection only when needed.

  window : when rho > eps, screen the next `window` unused scheduled layers and append the best
  hybrid : grow along the schedule; if a scheduled layer does not bring rho below eps at once,
           screen the whole schedule (reuse allowed) for the next layer
Same integrator, step budget and cost model as scripts/run_models.py.

    python scripts/run_hybrid.py --systems lih_3.0 hubbard_4 tfim2d_3x4 mfim2d_3x3 h4_2.0 --modes window hybrid
Writes results/hybrid.json.
"""
from __future__ import annotations
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ[_v] = "1"
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from dynamic_vite.systems import get_system
from dynamic_vite.methods import vite
import run_models as RM

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "hybrid.json")


def task(spec):
    name, mode, w, dtol = spec
    S, Hm, sched, _, _, _ = get_system(name)
    dt, steps = RM.SETTINGS[name.split("_")[0]]
    r = vite(S.H, Hm, S.E0, S.psi0, sched, mode=mode, eps=0.9, pool=sched, window=w, drop_tol=dtol, max_layers=len(sched),
             dtau=dt, n_steps=steps, gs=S.gs, var_stop=RM.VAR_STOP, method_name=f"{mode} (w={w})" if mode == "window" else (f"{mode} (drop {dtol})" if dtol else mode))
    prm = {"window": w} if mode == "window" else ({"drop_tol": dtol} if dtol else {})
    d = RM.summarise(r, mode, prm, S)
    d["screen_events"] = getattr(r, "screen_events", 0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["window", "hybrid"])
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--drop-tol", type=float, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=OUT, help="results file (use separate files for concurrent runs)")
    a = ap.parse_args()
    out = a.out
    res = json.load(open(out)) if os.path.exists(out) else []
    done = {(d["system"], d["kind"], json.dumps(d["params"])) for d in res}
    key = lambda m: json.dumps({"window": a.window} if m == "window" else ({"drop_tol": a.drop_tol} if a.drop_tol else {}))
    specs = [(s, m, a.window, a.drop_tol) for s in a.systems for m in a.modes if (s, m, key(m)) not in done]
    # system names in results are the System object's name; map back via spec order
    with Pool(a.workers) as p:
        for spec, d in zip(specs, p.imap(task, specs)):
            d["system"] = spec[0]
            res.append(d)
            json.dump(res, open(out, "w"))
            print(f"{spec[0]} {spec[1]}: done ({d['wall']:.0f}s), screen events {d['screen_events']}", flush=True)


if __name__ == "__main__":
    main()
