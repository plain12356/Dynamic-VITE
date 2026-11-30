"""Warm-start comparison and ablation of the first scheduled layer (paper, Sec. IV C).

The first scheduled layer G_1 of the mixed-field models is the collective single-site Y rotation.
Variants (schedule = the commutator schedule of the system):
  dyn_full     dynamic VITE (eps = 0.9), full schedule, reference |->^N
  dyn_noG1     dynamic VITE, schedule without G_1
  dyn_mf       dynamic VITE, full schedule, started from the optimized product state
  adapt_full   ADAPT-VQE with the schedule pool, reference |->^N
  adapt_mf     ADAPT-VQE with the schedule pool, started from the optimized product state
  avqite_mf    AVQITE with the schedule pool, started from the optimized product state
  strong       the stronger baselines of scripts/run_strong_baselines.py (qubit pool), started from
               the optimized product state
The optimized product state is exp(-i th* G_1)|->^N, with th* minimizing its energy (a classical
one-parameter optimization; no circuits are charged for it).

    python scripts/run_warmstart.py --systems mfim2d_3x3 mfim2d_3x3_hz1 mfim_12 mfim2d_3x4 \
        --variants dyn_full dyn_noG1 dyn_mf adapt_full adapt_mf avqite_mf strong
    python scripts/run_warmstart.py --systems mfim2d_3x3 mfim_12 mfim2d_3x4 --variants adapt_mf strong --seeds 1 2 3 4
Writes results/warmstart_ablation.json and results/warmstart_strong.json.
"""
from __future__ import annotations
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ[_v] = "1"
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from dynamic_vite.methods import vite, adapt_vqe

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TOLS = (1e-3, 1e-4, 1e-6)
JITTER = 1e-12           # same seeded perturbation as the ADAPT-type ensembles (Appendix E)


def load(name):
    """-> H, Hm, E0, gs, psi0, schedule, (dtau, n_steps)."""
    if name.startswith("mfim_"):
        import run_mfim as RM
        H, Hm, E0, gs, psi0, sched, _ = RM.system(int(name.split("_")[1]))
        return H, Hm, E0, gs, np.asarray(psi0), list(sched), (RM.DTAU, int(round(RM.TAU_MAX / RM.DTAU)))
    import run_models
    from dynamic_vite.systems import get_system
    S, Hm, sched, _, _, _ = get_system(name)
    return S.H, Hm, S.E0, S.gs, np.asarray(S.psi0), list(sched), run_models.SETTINGS[name.split("_")[0]]


def product_state(Hm, psi0, G1):
    E = lambda th: float(np.real(np.vdot(v := G1.apply(th, psi0), Hm @ v)))
    r = minimize_scalar(E, bounds=(-np.pi, np.pi), method="bounded", options=dict(xatol=1e-10))
    return G1.apply(r.x, psi0), float(r.x), float(r.fun)


def firsts(energy, E0, circuits, n_layers):
    e = np.maximum((np.asarray(energy) - E0) / abs(E0), 1e-16)
    d = {}
    for t in TOLS:
        h = np.nonzero(e < t)[0]
        d[f"C_{t:g}"] = float(circuits[h[0]]) if h.size else None
        d[f"L_{t:g}"] = int(n_layers[h[0]]) if h.size else None
    d["final_err"] = float(e[-1])
    return d


def task(spec):
    name, variant, seed = spec
    H, Hm, E0, gs, psi0, sched, (dt, steps) = load(name)
    G1 = sched[0]
    psi_mf, th, Emf = product_state(Hm, psi0, G1)
    info = dict(system=name, variant=variant, seed=seed, G1=G1.name, theta_mf=th,
                err_ref=float((np.real(np.vdot(psi0, Hm @ psi0)) - E0) / abs(E0)), err_mf=float((Emf - E0) / abs(E0)))
    common = dict(gs=gs, var_stop=1e-12, dtau=dt, n_steps=steps)
    jit = dict(jitter=JITTER, seed=seed) if seed else {}
    if variant == "dyn_full":
        r = vite(H, Hm, E0, psi0, sched, mode="dynamic", eps=0.9, method_name="dyn", **common)
    elif variant == "dyn_noG1":
        r = vite(H, Hm, E0, psi0, sched[1:], mode="dynamic", eps=0.9, method_name="dyn-noG1", **common)
    elif variant == "dyn_mf":
        r = vite(H, Hm, E0, psi_mf, sched, mode="dynamic", eps=0.9, method_name="dyn-mf", **common)
    elif variant == "adapt_full":
        r = adapt_vqe(H, Hm, E0, psi0, sched, gs=gs, grad_tol=1e-5, max_ops=len(sched), method_name="adapt", adjoint=True, **jit)
    elif variant == "adapt_mf":
        r = adapt_vqe(H, Hm, E0, psi_mf, sched, gs=gs, grad_tol=1e-5, max_ops=len(sched), method_name="adapt-mf", adjoint=True, **jit)
    elif variant == "avqite_mf":
        r = vite(H, Hm, E0, psi_mf, sched, mode="avqite", pool=sched, eps=0.9, max_layers=len(sched),
                 method_name="avqite-mf", **common)
    else:
        raise ValueError(variant)
    d = dict(info, **firsts(r.energy, E0, r.circuits, r.n_layers), wall=r.wall)
    return "ablation", d


def strong_task(spec):
    """Stronger baselines (qubit pool) from the optimized product state; settings of run_strong_baselines.py."""
    import run_strong_baselines as RSB
    name, kind, p = spec
    orig = RSB.load

    def warm_load(n):
        H, Hm, E0, psi0, gs, pools, st = orig(n)
        G1 = load(n)[5][0]
        return H, Hm, E0, product_state(Hm, np.asarray(psi0), G1)[0], gs, pools, st
    RSB.load = warm_load
    d = RSB.task(spec)
    s = dict(system=name, kind=kind, params=p, wall=d["wall"], **firsts(d["energy"], d["E0"], d["circuits"], d["n_layers"]))
    return "strong", s


def run(spec):
    return strong_task(spec[1:]) if spec[0] == "strong" else task(spec[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0], help="0 = unseeded run")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    import run_strong_baselines as RSB
    files = {"ablation": os.path.join(RES, "warmstart_ablation.json"), "strong": os.path.join(RES, "warmstart_strong.json")}
    res = {k: (json.load(open(f)) if os.path.exists(f) else []) for k, f in files.items()}
    done_a = {(d["system"], d["variant"], d.get("seed", 0)) for d in res["ablation"]}
    done_s = {(d["system"], d["kind"], json.dumps(d["params"], sort_keys=True)) for d in res["strong"]}
    specs = []
    for s in a.systems:
        for v in a.variants:
            if v == "strong":
                for sd in a.seeds:
                    for sp in RSB.specs_for(s):
                        if sd and sp[1] != "adapt":          # AVQITE has no optimizer: deterministic
                            continue
                        prm = dict(sp[2], **({"jitter": JITTER, "seed": sd} if sd else {}))
                        if (sp[0], sp[1], json.dumps(prm, sort_keys=True)) not in done_s:
                            specs.append(("strong", sp[0], sp[1], prm))
            else:
                specs += [("ab", s, v, sd) for sd in a.seeds if (s, v, sd) not in done_a]
    with Pool(a.workers) as p:
        for kind, d in p.imap_unordered(run, specs, chunksize=1):
            res[kind].append(d)
            json.dump(res[kind], open(files[kind], "w"), indent=1)
            print(kind, json.dumps(d), flush=True)


if __name__ == "__main__":
    main()
