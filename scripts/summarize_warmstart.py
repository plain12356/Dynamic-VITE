"""Table of the warm-start comparison and the ablation of the first scheduled layer (paper, Table V).

Circuits to reach each target relative to dynamic VITE (eps = 0.9, reference |->^N), from
results/warmstart_ablation.json and results/warmstart_strong.json (scripts/run_warmstart.py).
Seeded warm-start runs are summarized by their median (unseeded run included).

    python scripts/summarize_warmstart.py      # -> paper/table_warmstart.tex
"""
from __future__ import annotations
import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
SYSTEMS = [("mfim_12", r"Mixed-field 1D, $N=12$"), ("mfim2d_3x3", r"Mixed-field 2D, $3\times3$"),
           ("mfim2d_3x4", r"Mixed-field 2D, $3\times4$")]
TOLS = [("0.0001", r"$10^{-4}$"), ("1e-06", r"$10^{-6}$")]
COLS = [("ab", "dyn_noG1", None), ("ab", "adapt_mf", None), ("ab", "avqite_mf", None),
        ("st", "adapt", None), ("st", "adapt", "tetris"), ("st", "avqite", None)]


def dyn_reference(name):
    """Circuits of dynamic VITE (eps = 0.9) to each target, from the main runs."""
    if name.startswith("mfim_"):
        runs = [r for r in json.load(open(os.path.join(RES, "warmstart_ablation.json")))
                if r["system"] == name and r["variant"] == "dyn_full"]
        return {t: runs[0][f"C_{t}"] for t, _ in TOLS}
    for r in json.load(open(os.path.join(RES, f"models_{name}.json"))):
        if r["kind"] == "dynamic" and r["params"].get("eps") == 0.9:
            e = np.maximum((np.array(r["energy"]) - r["E0"]) / abs(r["E0"]), 1e-16)
            out = {}
            for t, _ in TOLS:
                h = np.nonzero(e < float(t))[0]
                out[t] = float(r["circuits"][h[0]]) if h.size else None
            return out


def value(kind, var, batch, name, t, ab, st):
    if kind == "ab":
        rs = [r for r in ab if r["system"] == name and r["variant"] == var]
    else:
        rs = [r for r in st if r["system"] == name and r["kind"] == var and r["params"].get("batch") == batch]
    if not rs:
        return None, 0
    vals = [r[f"C_{t}"] for r in rs]
    if sum(v is None for v in vals) * 2 > len(vals):
        return float("nan"), len(rs)
    return float(np.median([v if v is not None else np.inf for v in vals])), len(rs)


def fmt(x):
    if x is None:
        return ""
    if not np.isfinite(x):
        return "--"
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def main():
    ab = json.load(open(os.path.join(RES, "warmstart_ablation.json")))
    st = json.load(open(os.path.join(RES, "warmstart_strong.json")))
    lines = [r"\begin{tabular}{llcccccc}",
             r" & & no $G_1$ & \multicolumn{5}{c}{started from the optimized product state} \\",
             r"System & target & dyn.\ VITE & ADAPT & AVQITE & ADAPT, qubit & TETRIS, qubit & AVQITE, qubit \\",
             r"\hline"]
    for k, (name, lab) in enumerate(SYSTEMS):
        ref = dyn_reference(name)
        for j, (t, tlab) in enumerate(TOLS):
            cells = []
            for kind, var, batch in COLS:
                v, n = value(kind, var, batch, name, t, ab, st)
                if v is None:
                    cells.append("")
                elif ref[t] is None:
                    cells.append("--" if not np.isfinite(v) else "")
                else:
                    cells.append(fmt(v / ref[t]) if np.isfinite(v) else "--")
            lines.append(f"{lab if j == 0 else ''} & {tlab} & " + " & ".join(cells) + r" \\")
        if k < len(SYSTEMS) - 1:
            lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    out = os.path.join(ROOT, "paper", "table_warmstart.tex")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
