"""Summarize circuit costs from the original starting states."""
from __future__ import annotations
import csv, json, os
import numpy as np
RES = os.path.join(os.path.dirname(__file__), "..", "results")
# cost categories: (ledger kinds, label, color)
CATS = [(("energy", "H2"), r"$E$, $\langle H^2\rangle$", "#B0B0B0"), (("V",), "force $V$", "#009E73"),
        (("M",), "metric $M$", "#56B4E9"), (("screen",), "screening", "#E69F00"),
        (("opt",), "optimizer (BFGS)", "#7A5195")]


def rel(r):
    return np.maximum((np.array(r["energy"]) - r["E0"]) / abs(r["E0"]), 1e-16)


def hit(r, tol):
    h = np.nonzero(rel(r) < tol)[0]
    return int(h[0]) if h.size else None


def first(r, tol, key="circuits"):
    i = hit(r, tol)
    return np.nan if i is None else float(r[key][i])


def hz_name(hz):
    return f"mfim2d_3x3_hz{hz:g}"


def load_scan():
    """Load the transverse- and mixed-field 3x3 torus runs for the breakdown."""
    out = {}
    for hz in (0.0, 0.5):
        p = os.path.join(RES, f"models_{hz_name(hz)}.json")
        if os.path.exists(p):
            R = json.load(open(p))
            out[hz] = {r["kind"]: r for r in R}
    return out


def breakdown_runs():
    """Map each system label to its (method label, run) entries."""
    S = load_scan()
    B = json.load(open(os.path.join(RES, "breakdown.json"))) if os.path.exists(os.path.join(RES, "breakdown.json")) else []
    pick = lambda sysn, kind, **p: next((r for r in B if r["system"] == sysn and r["kind"] == kind and
                                         all(r["params"].get(a) == b for a, b in p.items()) and
                                         (kind != "adapt" or ("pool" in r["params"]) == ("pool" in p))), None)
    SBp = os.path.join(RES, "strong_baselines.json")
    SB = json.load(open(SBp)) if os.path.exists(SBp) else []

    import ensembles as ens

    def fine(sysn, kind, pool, batch=None):
        return next((r for r in SB if r["system"] == sysn and r["kind"] == kind and r["params"].get("pool") == pool
                     and r["params"].get("batch") == batch and not r["params"].get("abs_cut")), None)
    out = []
    if 0.0 in S:
        out.append(("TFIM 2D, $3\\times3$", [("dynamic VITE", S[0.0]["dynamic"]), ("AVQITE", S[0.0]["avqite"]),
                                               ("ADAPT-VQE", ens.representative("tfim2d_3x3", "adapt", {}) or S[0.0]["adapt"])]))
    if 0.5 in S:
        out.append(("Mixed-field 2D, $3\\times3$", [("dynamic VITE", S[0.5]["dynamic"]), ("AVQITE", S[0.5]["avqite"]),
                                                    ("ADAPT-VQE", ens.representative("mfim2d_3x3", "adapt", {}) or S[0.5]["adapt"]),
                                                    ("AVQITE, qubit", fine("mfim2d_3x3", "avqite", "qubit")),
                                                    ("TETRIS, qubit", ens.representative("mfim2d_3x3", "adapt", {"pool": "qubit", "batch": "tetris"})
                                                     or fine("mfim2d_3x3", "adapt", "qubit", "tetris"))]))
    if B:
        out.append(("Mixed-field 1D, $N=12$", [("dynamic VITE", pick("mfim_12", "dynamic")),
                                               ("AVQITE", pick("mfim_12", "avqite")),
                                               ("ADAPT-VQE", ens.representative("mfim_12", "adapt", {}) or pick("mfim_12", "adapt")),
                                               ("AVQITE, qubit", fine("mfim_12", "avqite", "qubit")),
                                               ("TETRIS, qubit", ens.representative("mfim_12", "adapt", {"pool": "qubit", "batch": "tetris"})
                                                or fine("mfim_12", "adapt", "qubit", "tetris"))]))
        out.append(("H$_4$, 2.0 Å", [("dynamic VITE", pick("h4_2.0", "dynamic")), ("AVQITE", pick("h4_2.0", "avqite")),
                                     ("ADAPT-VQE", ens.representative("h4_2.0", "adapt", {}) or pick("h4_2.0", "adapt")),
                                     ("ADAPT (UCCSD)", ens.representative("h4_2.0", "adapt", {"pool": "uccsd", "max_ops": 40})
                                      or pick("h4_2.0", "adapt", pool="uccsd")),
                                     ("AVQITE, QEB", fine("h4_2.0", "avqite", "qeb")),
                                     ("TETRIS, QEB", ens.representative("h4_2.0", "adapt", {"pool": "qeb", "batch": "tetris"})
                                      or fine("h4_2.0", "adapt", "qeb", "tetris"))]))
    return out


def write_breakdown(tol=1e-4):
    rows = []
    for system, methods in breakdown_runs():
        dynamic_cost = first(methods[0][1], tol)
        for method, run in methods:
            i = hit(run, tol) if run else None
            if i is None:
                rows.append([system, method, np.nan] + [np.nan] * len(CATS))
                continue
            costs = run["by_kind_hist"][i]
            total = sum(costs.values())
            assert abs(total - run["circuits"][i]) < 1e-6 * max(total, 1)
            shares = [sum(costs.get(kind, 0.0) for kind in kinds) / total for kinds, _, _ in CATS]
            rows.append([system, method, total / dynamic_cost] + shares)

    with open(os.path.join(RES, "breakdown.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "method", "cost_over_dyn"] + [l for _, l, _ in CATS])
        w.writerows(rows)


if __name__ == "__main__":
    write_breakdown()
