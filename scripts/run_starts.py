"""Every method from every candidate starting state (version 4; see dynamic_vite/starts.py).

The original starts (|->^N for the Ising models, Neel for Hubbard, Hartree-Fock for molecules) are in
the existing result files. This script runs the alternative starts: the best product state ('@tilt')
for the Ising models, and the RHF and UHF determinants ('@rhf', '@uhf') for the Hubbard chains, with
the same methods, settings and cost model. For dynamic VITE (and for AVQITE and ADAPT-VQE with the
schedule as pool) the schedule is rebuilt from the parent Hamiltonian of the start.

    python scripts/run_starts.py --groups main mfim strong
    python scripts/run_starts.py --groups scaling
Writes results/starts.json.
"""
from __future__ import annotations
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ[_v] = "1"
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "starts.json")
KEEP = ("method", "n", "E0", "energy", "n_layers", "circuits", "layers", "wall", "by_kind", "by_kind_hist")
HZ = ("0", "0.1", "0.25", "0.75", "1")
QUBIT = [("adapt", {"pool": "qubit"}), ("adapt", {"pool": "qubit", "batch": "tetris"}), ("avqite", {"pool": "qubit"})]


def task(spec):
    src, name, kind, p = spec
    if src == "models":
        import run_models as RM
        d = RM.task((name, kind, p))
    elif src == "mfim":
        import run_mfim
        base, _, start = name.partition("@")
        d = run_mfim.task((kind, int(base.split("_")[1]), dict(p, start=start)))
    elif src == "warm":           # tilted start with the schedule of the original parent |->^N as pool (version 3 warm start)
        import numpy as np
        import run_warmstart as RW
        from dynamic_vite.methods import adapt_vqe
        H, Hm, E0, gs, psi0, sched, _ = RW.load(name.partition("@")[0])      # 'mfim_<N>' loads the ring of N sites
        psi_mf = RW.product_state(Hm, psi0, sched[0])[0]
        jit = {"jitter": p["jitter"], "seed": p["seed"]} if p.get("seed") else {}
        r = adapt_vqe(H, Hm, E0, psi_mf, sched, gs=gs, grad_tol=1e-5, max_ops=len(sched), adjoint=True,
                      method_name="ADAPT-VQE (warm, |->-schedule pool)", **jit)
        d = {k: getattr(r, k) for k in KEEP if hasattr(r, k)}
    else:
        import run_strong_baselines as RSB
        d = RSB.task((name, kind, p))
    out = {k: d[k] for k in KEEP if k in d}
    out.update(src=src, system=name, kind=kind, params=p)
    return out


def specs(groups):
    sp = []
    if "main" in groups:
        names = ["mfim2d_3x3@tilt", "mfim2d_3x4@tilt", "tfim2d_3x3@tilt", "tfim2d_3x4@tilt",
                 "hubbard_4@rhf", "hubbard_4@uhf", "hubbard_6@rhf", "hubbard_6@uhf"] + [f"mfim2d_3x3_hz{h}@tilt" for h in HZ]
        for n in names:
            sp += [("models", n, "dynamic", {"eps": 0.9}), ("models", n, "avqite", {}),
                   ("models", n, "adapt", {"max_ops": 40} if n.startswith("hubbard_6") else {})]
    if "hub80" in groups:            # ADAPT-VQE on the six-site chain with the full schedule length as cap
        sp += [("models", n, "adapt", {"max_ops": 80}) for n in ("hubbard_6@rhf", "hubbard_6@uhf")]
    if "mfim" in groups:
        sp += [("mfim", "mfim_12@tilt", "dynamic", {"eps": 0.9}), ("mfim", "mfim_12@tilt", "avqite", {"eps": 0.9}),
               ("mfim", "mfim_12@tilt", "adapt", {})]
    if "strong" in groups:
        for n in ["mfim2d_3x3@tilt", "mfim2d_3x4@tilt", "mfim_12@tilt"] + [f"mfim2d_3x3_hz{h}@tilt" for h in HZ]:
            sp += [("strong", n, k, p) for k, p in QUBIT]
    if "strong_tfim" in groups:
        for n in ["tfim2d_3x3", "tfim2d_3x3@tilt", "tfim2d_3x4", "tfim2d_3x4@tilt"]:
            sp += [("strong", n, k, p) for k, p in QUBIT]
    if "strong_hub" in groups:
        HUB = [("adapt", {"pool": "gsd"}), ("adapt", {"pool": "gsd", "batch": "tetris"}), ("adapt", {"pool": "qeb"}),
               ("adapt", {"pool": "qeb", "batch": "tetris"}), ("avqite", {"pool": "qeb"})]
        for n in ["hubbard_4", "hubbard_4@rhf", "hubbard_4@uhf"]:
            sp += [("strong", n, k, p) for k, p in HUB]
        # L = 6 (870 GSD / 570 QEB operators, hours per run): the variants that were cheapest at L = 4
        sp += [("strong", "hubbard_6@rhf", "adapt", {"pool": "gsd", "batch": "tetris"}),
               ("strong", "hubbard_6@uhf", "adapt", {"pool": "gsd", "batch": "tetris"}),
               ("strong", "hubbard_6@uhf", "adapt", {"pool": "qeb", "batch": "tetris"}),
               ("strong", "hubbard_6", "adapt", {"pool": "gsd"}),
               ("strong", "hubbard_6@rhf", "avqite", {"pool": "qeb"})]
    if "seeds" in groups:             # seeded ensembles (jitter 1e-12) where a new start is ADAPT-VQE's best and the comparison is close
        for src, n in [("models", "mfim2d_3x3@tilt"), ("models", "mfim2d_3x3_hz0.75@tilt"), ("models", "hubbard_4@rhf"),
                       ("models", "mfim2d_3x4@tilt")]:
            for s_ in (1, 2, 3, 4):
                sp.append((src, n, "adapt", {"jitter": 1e-12, "seed": s_}))
    if "seeds6" in groups:
        for s_ in (1, 2, 3, 4):
            sp.append(("models", "hubbard_6@rhf", "adapt", {"max_ops": 80, "jitter": 1e-12, "seed": s_}))
    if "tfim_strong" in groups:       # stronger baselines on the transverse-field models (version 4.1)
        for n in ["tfim1d_12", "tfim2d_3x4", "tfim2d_3x4@tilt"]:
            sp += [("strong", n, k, p) for k, p in QUBIT]
    if "n16" in groups:               # mixed-field ring N = 16 from the tilted start: dynamic VITE and warm-started ADAPT-VQE
        sp += [("mfim", "mfim_16@tilt", "dynamic", {"eps": 0.9}), ("warm", "mfim_16@tilt", "adapt", {"pool_parent": "minus"})]
    if "hzseeds" in groups:           # seeds for ADAPT-VQE at its best start across the field scan
        for n in ["mfim2d_3x3_hz0.1", "mfim2d_3x3_hz0.25@tilt", "mfim2d_3x3_hz1@tilt"]:
            sp += [("models", n, "adapt", {"jitter": 1e-12, "seed": s_}) for s_ in (1, 2, 3, 4)]
    # ---- runs skipped so far because of their simulation time (scripts/run_tomorrow.sh) ----
    if "hub6_rest" in groups:         # remaining stronger baselines on the six-site Hubbard chain (hours each)
        sp += [("strong", "hubbard_6@rhf", "adapt", {"pool": "gsd"}), ("strong", "hubbard_6@uhf", "adapt", {"pool": "gsd"}),
               ("strong", "hubbard_6", "adapt", {"pool": "gsd", "batch": "tetris"}),
               ("strong", "hubbard_6", "adapt", {"pool": "qeb"}), ("strong", "hubbard_6@uhf", "adapt", {"pool": "qeb"}),
               ("strong", "hubbard_6", "adapt", {"pool": "qeb", "batch": "tetris"}),
               ("strong", "hubbard_6", "avqite", {"pool": "qeb"}), ("strong", "hubbard_6@uhf", "avqite", {"pool": "qeb"})]
    if "n16_strong" in groups:        # qubit-pool baselines on the 16-site mixed-field ring from the tilted start
        sp += [("strong", "mfim_16@tilt", k, p) for k, p in QUBIT]
    if "static_tilt" in groups:       # fixed-depth scans from the tilted start (best fixed depth at the new best starts)
        for n, Ls in [("mfim2d_3x3@tilt", (1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 30, 40)),
                      ("mfim2d_3x4@tilt", (2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40))]:
            sp += [("models", n, "static", {"L": L}) for L in Ls]
        sp += [("mfim", "mfim_12@tilt", "static", {"L": L}) for L in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40)]
    if "strong_seeds" in groups:      # seeds for the ADAPT-type stronger baselines that are single runs
        for s_ in (1, 2, 3, 4):
            j = {"jitter": 1e-12, "seed": s_}
            sp += [("strong", "hubbard_4@uhf", "adapt", dict({"pool": "gsd", "batch": "tetris"}, **j)),
                   ("strong", "hubbard_4", "adapt", dict({"pool": "gsd"}, **j)),
                   ("strong", "hubbard_6@rhf", "adapt", dict({"pool": "gsd", "batch": "tetris"}, **j)),
                   ("strong", "tfim2d_3x4", "adapt", dict({"pool": "qubit", "batch": "tetris"}, **j)),
                   ("strong", "tfim1d_12", "adapt", dict({"pool": "qubit", "batch": "tetris"}, **j))]
            sp += [("strong", f"mfim_{N}@tilt", "adapt", dict({"pool": "qubit", "batch": "tetris"}, **j)) for N in (8, 10, 14)]
            sp += [("strong", f"mfim2d_3x3_hz{h}", "adapt", dict({"pool": "qubit", "batch": "tetris"}, **j)) for h in ("0.1", "0.25", "1")]
    if "ccsd_init" in groups:         # CCSD-informed adaptive baselines: UCCSD pool with new operators from their CCSD amplitude
        for n in ("h4_1.5", "h4_2.0", "lih_1.6", "lih_3.0", "h6_1.5"):
            cap = 120 if n.startswith("h6") else 40
            sp.append(("models", n, "adapt", {"pool": "uccsd", "init": "ccsd", "max_ops": cap}))
            if not n.startswith("h6"):
                sp.append(("strong", n, "adapt", {"pool": "uccsd", "batch": "tetris", "init": "ccsd"}))
    if "eps01_ccsd" in groups:        # threshold 0.1 for dynamic VITE with the CCSD order
        sp += [("models", n + "_ccsd", "dynamic", {"eps": 0.1}) for n in ("h4_1.5", "h4_2.0", "lih_1.6", "lih_3.0", "h6_1.5")]
    if "static_ccsd" in groups:       # fixed-depth scans of the CCSD-ordered molecular schedules
        import run_models as RM
        for n in ("h4_1.5", "h4_2.0", "lih_1.6", "lih_3.0"):
            Ls = RM.STATIC.get(n, RM.STATIC["lih_3.0"])
            sp += [("models", n + "_ccsd", "static", {"L": L}) for L in Ls]
    if "static_ccsd_h6" in groups:    # fixed-depth scan of the CCSD-ordered H6 schedule (160 layers; slow)
        sp += [("models", "h6_1.5_ccsd", "static", {"L": L}) for L in (60, 80, 100, 120, 140, 160)]
    if "bk" in groups:                # rerun of a version 3 run that stored no per-quantity breakdown (for the breakdown figure)
        sp += [("models", "mfim2d_3x4", "avqite", {})]
    if "warm" in groups:
        sp += [("warm", "mfim_12@tilt", "adapt", {"pool_parent": "minus"})]
        sp += [("warm", "mfim_12@tilt", "adapt", {"pool_parent": "minus", "jitter": 1e-12, "seed": s_}) for s_ in (1, 2, 3, 4)]
    if "extra" in groups:             # threshold 0.1 and fixed depths for dynamic VITE at its new best starts
        for n in ("mfim2d_3x3@tilt", "mfim2d_3x4@tilt", "hubbard_4@rhf", "hubbard_6@rhf"):
            sp.append(("models", n, "dynamic", {"eps": 0.1}))
        sp.append(("mfim", "mfim_12@tilt", "dynamic", {"eps": 0.1}))
        sp += [("models", "hubbard_4@rhf", "static", {"L": L}) for L in (2, 4, 6, 8, 10, 12, 15, 18, 20, 22, 25, 30, 40)]
        sp += [("models", "hubbard_6@rhf", "static", {"L": L}) for L in (10, 20, 30, 40, 50, 60, 70, 80)]
    if "scaling" in groups:           # mixed-field ring from the tilted start, N = 8, 10, 14
        for N in (14, 10, 8):
            sp += [("mfim", f"mfim_{N}@tilt", "dynamic", {"eps": 0.9})]
            sp += [("strong", f"mfim_{N}@tilt", k, p) for k, p in QUBIT]
            sp += [("warm", f"mfim_{N}@tilt", "adapt", {"pool_parent": "minus"})]
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else []
    key = lambda s: (s[0], s[1], s[2], json.dumps(s[3], sort_keys=True))
    done = {(d["src"], d["system"], d["kind"], json.dumps(d["params"], sort_keys=True)) for d in res}
    todo = [s for s in specs(a.groups) if key(s) not in done]
    # quick runs first, so that the main comparison fills in early; the Hubbard L = 6 stronger baselines last
    slow = lambda s: (("3x4" in s[1]) or ("hubbard_6" in s[1]) or ("_16" in s[1]) or ("_14" in s[1])) and s[2] == "adapt"
    todo.sort(key=lambda s: (s[0] == "strong" and "hubbard_6" in s[1], slow(s), "_hz" in s[1]))
    print(f"{len(todo)} runs to do", flush=True)
    with Pool(a.workers) as p:
        for d in p.imap_unordered(task, todo, chunksize=1):
            res.append(d)
            json.dump(res, open(a.out, "w"))
            print(f"  {d['system']} {d['src']} {d['kind']} {d['params']}: done ({d['wall']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
