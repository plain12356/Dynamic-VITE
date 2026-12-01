"""Table of the molecular schedule orders (Supplemental Material, table sm_molecules).

Circuits of dynamic VITE with the CCSD order (eps = 0.9), and of the other methods relative to it, when
chemical accuracy (E - E0 < 1.6 mHa) and a relative error of 1e-4 are first reached. All values come from
scripts/collect_v4.py, so seeded ADAPT-type runs enter as medians, exactly as in the main summary table.

    python scripts/summarize_molecules.py      # -> paper/table_molecules.tex
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import collect_v4 as C

ROOT = os.path.join(os.path.dirname(__file__), "..")
SYSTEMS = [("h4_1.5", r"H$_4$, 1.5 \AA"), ("h4_2.0", r"H$_4$, 2.0 \AA"), ("lih_1.6", r"LiH, 1.6 \AA"),
           ("lih_3.0", r"LiH, 3.0 \AA"), ("h6_1.5", r"H$_6$, 1.5 \AA")]
COLS = [["dyn"], ["avqite"], ["avqite_ccsd"], ["adapt"], ["adapt_ccsd"], ["adapt_uccsd"], ["tetris_uccsd"],
        ["adapt_qeb", "tetris_qeb", "avqite_qeb"]]


def fmt(v, c0):
    if v is None:
        return ""
    if not np.isfinite(v):
        return "--"
    r = v / c0
    return f"{r:.2f}" if r < 10 else f"{r:.0f}"


def sci(x):
    if not np.isfinite(x):
        return "--"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\!\\times\\!10^{{{int(e)}}}$"


def main():
    lines = [r"\begin{tabular}{llccccccccc}",
             r" & & CCSD order & default & \multicolumn{2}{c}{AVQITE} & \multicolumn{2}{c}{ADAPT} & ADAPT & TETRIS & best \\",
             r"System & target & dyn.\ VITE & dyn.\ VITE & default & CCSD & default & CCSD & UCCSD & UCCSD & QEB \\",
             r"\hline"]
    for k, (s, lab) in enumerate(SYSTEMS):
        for j, (t, tl) in enumerate((("chem", r"chem.\ acc."), (1e-4, r"$10^{-4}$"))):
            c0, _ = C.best(s, "dyn_ccsd", t)
            if c0 is None:
                continue
            cells = [sci(c0)]
            for ms in COLS:
                vals = [C.best(s, m, t)[0] for m in ms]
                vals = [v for v in vals if v is not None]
                cells.append(fmt(min(vals), c0) if vals else "")
            lines.append(f"{lab if j == 0 else ''} & {tl} & " + " & ".join(cells) + r" \\")
        if k < len(SYSTEMS) - 1:
            lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    open(os.path.join(ROOT, "paper", "table_molecules.tex"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
