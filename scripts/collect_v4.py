"""All runs of every method from every starting state, in one place (version 4).

record = dict(system, start, method, variant, seed, cost: {target: circuits or inf}, layers: {target: n})
  system  : base name ('mfim_12', 'mfim2d_3x3', 'mfim2d_3x3_hz0.1', 'tfim2d_3x4', 'hubbard_4', 'h4_1.5', ...)
            ('mfim2d_3x3_hz0.5' is 'mfim2d_3x3')
  start   : 'minus', 'tilt', 'neel', 'rhf', 'uhf', 'hf'
  method  : 'dyn', 'dyn01', 'avqite', 'adapt', 'adapt_uccsd', 'adapt_qubit', 'tetris_qubit', 'avqite_qubit',
            'adapt_qeb', 'tetris_qeb', 'tetris_uccsd', 'avqite_qeb', 'static'
  variant : e.g. 'L=12' for static, 'pool=minus' for warm-started runs with the schedule pool of the
            original parent, 'cut=0.01' for AVQITE with an absolute cutoff, '' otherwise.

best(system, method, target) -> (circuits, start): median over seeds for each start and variant, then the
minimum over starts and variants (each method from the start that suits it best).
"""
from __future__ import annotations
import json, os
from functools import lru_cache
import numpy as np

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
CHEM = 0.0016
DEFAULT_START = lambda s: ("neel" if s.startswith("hubbard") else "hf" if s.startswith(("h4", "lih", "h6")) else "minus")


def _ld(f):
    p = os.path.join(RES, f)
    return json.load(open(p)) if os.path.exists(p) else []


def _traj(r):
    e = np.maximum((np.asarray(r["energy"], float) - r["E0"]) / abs(r["E0"]), 1e-16)
    c = np.asarray(r["circuits"], float)
    nl = np.asarray(r["n_layers"]) if r.get("n_layers") is not None and len(r["n_layers"]) == len(e) else None
    cost, lay = {}, {}
    targets = list(TARGETS) + [("chem", CHEM / abs(r["E0"]))]
    for t in targets:
        lab, tv = (t if isinstance(t, tuple) else (t, t))
        h = np.nonzero(e < tv)[0]
        cost[lab] = float(c[h[0]]) if h.size else np.inf
        lay[lab] = int(nl[h[0]]) if (h.size and nl is not None) else None
    cost["final"] = float(e[-1])
    return cost, lay


def _method(kind, p):
    m, v = _method0(kind, p)
    if m is not None and p.get("init") == "ccsd":
        m += "_init"                       # new operators start from their CCSD amplitude
    return m, v


def _method0(kind, p):
    p = {k: v for k, v in p.items() if k not in ("jitter", "seed", "max_ops", "start", "init")}
    pool, batch = p.get("pool"), p.get("batch")
    if kind == "dynamic":
        return ("dyn" if p.get("eps", 0.9) == 0.9 else "dyn01" if p.get("eps") == 0.1 else None), ""
    if kind == "static":
        return "static", f"L={p.get('L', p.get('depth'))}"
    if kind == "avqite":
        if pool is None:
            return "avqite", ""
        return f"avqite_{pool}", (f"cut={p['abs_cut']:g}" if p.get("abs_cut") else "")
    if kind == "adapt":
        if pool is None:
            return ("adapt" if not p.get("normalize") else None), ""
        return (("tetris_" if batch else "adapt_") + pool), ""
    return None, ""


def _split(name):
    base, _, start = name.partition("@")
    if base == "mfim2d_3x3_hz0.5":
        base = "mfim2d_3x3"
    if base == "mfim2d_3x3_hz0":                # the same model as the 3x3 transverse-field torus
        base = "tfim2d_3x3"
    return base, (start or DEFAULT_START(base))


def _add(out, system, start, kind, params, r, seed=None, variant=""):
    m, v = _method(kind, params)
    if system == "hubbard_6" and kind == "adapt" and params.get("max_ops") == 40 and not params.get("pool"):
        v = "cap=40"                 # ADAPT-VQE capped at 40 operators (version 3); the 80-operator runs are the main entry
    if m is None:
        return
    cost, lay = _traj(r)
    out.append(dict(system=system, start=start, method=m, variant=variant or v, seed=seed, cost=cost, layers=lay,
                    traj=(np.asarray(r["circuits"], float), np.maximum((np.asarray(r["energy"], float) - r["E0"]) / abs(r["E0"]), 1e-16)),
                    bk=r.get("by_kind_hist"), nl=r.get("n_layers")))


@lru_cache(maxsize=None)
def records():
    out = []
    # original starts: 2D, Hubbard and molecular main runs
    for f in sorted(os.listdir(RES)):
        if f.startswith("models_") and f.endswith(".json"):
            stem = f[len("models_"):-5]
            for suf in ("_adapt40", "_static"):
                stem = stem.replace(suf, "")
            if stem.endswith(("_mp2", "_ccsd", "_ent")):
                continue
            sysn, start = _split(stem)
            for r in _ld(f):
                _add(out, sysn, start, r["kind"], r["params"], r)
    # 1D mixed-field ring
    for f in ("mfim_eps.json", "mfim_avqite.json", "mfim_adapt.json", "mfim_static.json"):
        for r in _ld(f):
            _add(out, f"mfim_{r['n']}", "minus", r["kind"], r["params"], r)
    # 1D TFIM benchmark
    for r in _ld("main.json"):
        _add(out, f"tfim1d_{r['n']}", "minus", "dynamic", {"eps": 0.9}, r)
    for r in _ld("eps.json"):                     # threshold scan on the TFIM ring, N = 12
        if r["params"].get("eps") == 0.1:
            _add(out, f"tfim1d_{r['n']}", "minus", "dynamic", {"eps": 0.1}, r)
    for r in _ld("bench.json"):
        if r["kind"] in ("dynamic", "avqite", "adapt"):
            _add(out, f"tfim1d_{r['n']}", "minus", r["kind"], r["params"] if r["kind"] != "dynamic" else {"eps": 0.9}, r)
    # stronger baselines and scaling
    for f in ("strong_baselines.json", "strong_baselines_hz.json", "strong_baselines_abs.json",
              "strong_baselines_abs_spin.json", "scaling.json"):
        for r in _ld(f):
            sysn, start = _split(r["system"])
            _add(out, sysn, start, r["kind"], r["params"], r)
    # seeded ensembles
    for r in _ld("adapt_ensembles.json"):
        sysn, start = _split(r["system"])
        _add(out, sysn, start, r["kind"], r["params"], r, seed=r["seed"])
    # molecules (Hartree-Fock start, default order only)
    for r in _ld("molecules.json"):
        if r["system"].endswith("_ccsd"):        # CCSD-ordered schedule (as schedule of dynamic VITE or pool): methods '<m>_ccsd'
            m, v = _method(r["kind"], r["params"])
            if m in ("dyn", "avqite", "adapt"):
                cost, lay = _traj(r)
                out.append(dict(system=r["system"][:-5], start="hf", method=m + "_ccsd", variant=v, seed=r["params"].get("seed"),
                                cost=cost, layers=lay,
                                traj=(np.asarray(r["circuits"], float), np.maximum((np.asarray(r["energy"], float) - r["E0"]) / abs(r["E0"]), 1e-16)),
                                bk=r.get("by_kind_hist"), nl=r.get("n_layers")))
            continue
        sysn, start = _split(r["system"])
        p = r["params"]
        _add(out, sysn, start, r["kind"], p, r, seed=p.get("seed"))
    # version 3 warm starts: tilted start, schedule pool of the original parent |->^N
    have_warm = bool(_ld("starts_warm.json"))
    for r in _ld("warmstart_ablation.json"):
        if have_warm and r["system"] == "mfim_12" and r["variant"] == "adapt_mf":
            continue
        # (dynamic VITE needs the start to be the ground state of its parent, so its v3 warm runs are not used)
        m = {"adapt_mf": ("adapt", "pool=minus"), "avqite_mf": ("avqite", "pool=minus")}.get(r["variant"])
        if m:
            cost = {t: (r.get(f"C_{t:g}") if r.get(f"C_{t:g}") is not None else np.inf) for t in (1e-3, 1e-4, 1e-6)}
            sysn, _ = _split(r["system"])
            out.append(dict(system=sysn, start="tilt", method=m[0], variant=m[1], seed=r.get("seed") or 0,
                            cost=cost, layers={t: r.get(f"L_{t:g}") for t in (1e-3, 1e-4, 1e-6)}))
    for r in _ld("warmstart_strong.json"):
        m, _ = _method(r["kind"], r["params"])
        cost = {t: (r.get(f"C_{t:g}") if r.get(f"C_{t:g}") is not None else np.inf) for t in (1e-3, 1e-4, 1e-6)}
        sysn, _ = _split(r["system"])
        out.append(dict(system=sysn, start="tilt", method=m, variant="v3", seed=r["params"].get("seed", 0),
                        cost=cost, layers={t: r.get(f"L_{t:g}") for t in (1e-3, 1e-4, 1e-6)}))
    # version 4: alternative starts
    for r in _ld("starts.json") + _ld("starts_seeds.json") + _ld("starts_static.json") + _ld("starts_warm.json") + _ld("starts_scaling.json") + _ld("starts_v41.json") + _ld("starts_bk.json") + _ld("starts_tomorrow.json") + _ld("starts_ccsd.json") + _ld("starts_static_ccsd.json"):
        if r["system"].endswith("_ccsd"):     # CCSD-ordered schedule: methods '<m>_ccsd'
            m, v = _method(r["kind"], r["params"])
            if m is not None:
                cost, lay = _traj(r)
                out.append(dict(system=r["system"][:-5], start="hf", method=m + "_ccsd", variant=v,
                                seed=r["params"].get("seed", 0), cost=cost, layers=lay,
                                traj=(np.asarray(r["circuits"], float), np.maximum((np.asarray(r["energy"], float) - r["E0"]) / abs(r["E0"]), 1e-16)),
                                bk=r.get("by_kind_hist"), nl=r.get("n_layers")))
            continue
        sysn, start = _split(r["system"])
        var = "pool=minus" if r["params"].get("pool_parent") == "minus" else ""
        _add(out, sysn, start, r["kind"], {k: v for k, v in r["params"].items() if k != "pool_parent"}, r,
             seed=r["params"].get("seed", 0), variant=var)   # unseeded run = seed 0
    return out


def _median(vals):
    vals = list(vals)
    fin = [v for v in vals if np.isfinite(v)]
    if not vals or len(fin) < len(vals) / 2:
        return np.inf
    return float(np.median(fin))


def groups(system, method, target):
    """{(start, variant): (median cost, number of runs)} ; seeded runs replace the unseeded one when present."""
    rs = [r for r in records() if r["system"] == system and r["method"] == method and target in r["cost"]]
    g = {}
    for r in rs:
        g.setdefault((r["start"], r["variant"]), []).append(r)
    res = {}
    for k, v in g.items():
        seeded = [r for r in v if r["seed"] is not None]
        use = seeded if len(seeded) >= 3 else v
        res[k] = (_median(r["cost"][target] for r in use), len(use))
    return res


def best(system, method, target, starts=None):
    g = groups(system, method, target)
    if starts is not None:
        g = {k: v for k, v in g.items() if k[0] in starts}
    if not g:
        return None, None
    k = min(g, key=lambda k: (g[k][0], k))
    return g[k][0], k[0]


if __name__ == "__main__":
    import collections
    c = collections.Counter((r["system"], r["start"], r["method"]) for r in records())
    for k in sorted(c):
        print(k, c[k])
