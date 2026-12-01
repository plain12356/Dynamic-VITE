"""Table of the hybrid growth tests (paper, Table VIII): circuits relative to dynamic VITE (eps = 0.9).

Reads results/hybrid.json (rules: rho stays above eps; window of 5; the 10% drop rule, also stored there, gave identical results) and results/hybrid_tol001.json
(1% drop rule), and the dynamic VITE and AVQITE runs of results/models_<system>.json.

    python scripts/summarize_hybrid.py      # -> paper/table_hybrid.tex
"""
from __future__ import annotations
import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
SYSTEMS = [("h4_2.0_ccsd", r"H$_4$, 2.0 \AA, RHF"), ("mfim2d_3x3", r"Mixed-field 2D, $3\times3$, $|{-}\rangle$"),
           ("mfim2d_3x3@tilt", r"\quad tilted"), ("hubbard_4", r"Hubbard, $L=4$, N\'eel"), ("hubbard_4@rhf", r"\quad RHF"),
           ("tfim2d_3x4", r"TFIM 2D, $3\times4$, $|{-}\rangle$"), ("lih_3.0_ccsd", r"LiH, 3.0 \AA, RHF"),
           ("h6_1.5_ccsd", r"H$_6$, 1.5 \AA, RHF")]
# molecules use the CCSD-ordered schedule (version 4.3): results/hybrid_ccsd.json; dynamic VITE and AVQITE from molecules.json
# version 4.4: the mixed-field torus and the Hubbard chain also from their best states (tilted, RHF): results/hybrid_v4.json,
# dynamic VITE and AVQITE from results/starts.json
TOLS = [(1e-3, r"$10^{-3}$"), (1e-4, r"$10^{-4}$")]


def first(r, t):
    e = np.maximum((np.array(r["energy"]) - r["E0"]) / abs(r["E0"]), 1e-16)
    h = np.nonzero(e < t)[0]
    return float(r["circuits"][h[0]]) if h.size else None


def fmt(x):
    if x is None:
        return "--"
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def main():
    H = json.load(open(os.path.join(RES, "hybrid.json")))
    pc = os.path.join(RES, "hybrid_ccsd.json")
    if os.path.exists(pc):
        H = H + [d for d in json.load(open(pc)) if not d["params"].get("drop_tol")]
    p1 = os.path.join(RES, "hybrid_tol001.json")
    H1 = json.load(open(p1)) if os.path.exists(p1) else []
    if os.path.exists(pc):
        H1 = H1 + [d for d in json.load(open(pc)) if d["params"].get("drop_tol")]
    pv = os.path.join(RES, "hybrid_v4.json")
    if os.path.exists(pv):
        V = json.load(open(pv))
        H = H + [d for d in V if not d["params"].get("drop_tol")]
        H1 = H1 + [d for d in V if d["params"].get("drop_tol")]
    MOL = json.load(open(os.path.join(RES, "molecules.json")))
    ST = json.load(open(os.path.join(RES, "starts.json")))
    lines = [r"\begin{tabular}{llcccc}",
             r"System, start & target & AVQITE & hybrid, $\rho>\epsilon$ & hybrid, 1\% & window \\",
             r"\hline"]
    for k, (name, lab) in enumerate(SYSTEMS):
        runs = ([dict(d) for d in MOL if d["system"] == name and d["src"] == "main" and "seed" not in d["params"]]
                if name.endswith("_ccsd") else [d for d in ST if d["system"] == name] if "@" in name else json.load(open(os.path.join(RES, f"models_{name}.json"))))
        dyn = [r for r in runs if r["kind"] == "dynamic" and r["params"].get("eps") == 0.9][0]
        av = [r for r in runs if r["kind"] == "avqite" and not r["params"]][0]
        pick = lambda src, kind, prm: next((r for r in src if r["system"] == name and r["kind"] == kind and r["params"] == prm), None)
        cols = [av, pick(H, "hybrid", {}), pick(H1, "hybrid", {"drop_tol": 0.01}),
                pick(H, "window", {"window": 5})]
        for j, (t, tl) in enumerate(TOLS):
            d0 = first(dyn, t)
            cells = [fmt(first(c, t) / d0) if (c is not None and first(c, t) and d0) else "--" for c in cols]
            lines.append(f"{lab if j == 0 else ''} & {tl} & " + " & ".join(cells) + r" \\")
        if k < len(SYSTEMS) - 1:
            lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    open(os.path.join(ROOT, "paper", "table_hybrid.tex"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
