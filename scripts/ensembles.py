"""Access to the seeded ADAPT-type ensembles (results/adapt_ensembles.json).

Tables use the median, over seeds, of the circuits needed to reach each target; figures use the
representative run, the seed whose cost to reach 1e-4 is the median (lower median for even counts).
"""
from __future__ import annotations
import json, os
from functools import lru_cache
import numpy as np

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def _rel(r):
    return np.maximum((np.array(r["energy"]) - r["E0"]) / abs(r["E0"]), 1e-16)


def _first(r, tol, key="circuits"):
    h = np.nonzero(_rel(r) < tol)[0]
    return float(r[key][h[0]]) if h.size else np.nan


@lru_cache(maxsize=None)
def _load():
    p = os.path.join(RES, "adapt_ensembles.json")
    return json.load(open(p)) if os.path.exists(p) else []


def _key(params):
    return json.dumps(params, sort_keys=True)


def runs(system, kind, params):
    return [r for r in _load() if r["system"] == system and r["kind"] == kind and _key(r["params"]) == _key(params)]


def has(system, kind, params):
    return len(runs(system, kind, params)) > 0


def costs(system, kind, params, tol, key="circuits"):
    return [_first(r, tol, key) for r in runs(system, kind, params)]


def median_cost(system, kind, params, tol, key="circuits"):
    c = [x for x in costs(system, kind, params, tol, key) if np.isfinite(x)]
    rs = runs(system, kind, params)
    if not rs or len(c) < len(rs) / 2:          # target missed by most seeds
        return np.nan
    return float(np.median(c))


def representative(system, kind, params, tol=1e-4):
    rs = runs(system, kind, params)
    if not rs:
        return None
    c = [(_first(r, tol), r["seed"], r) for r in rs]
    c = sorted([x for x in c if np.isfinite(x[0])], key=lambda x: (x[0], x[1]))
    return c[(len(c) - 1) // 2][2] if c else rs[0]
