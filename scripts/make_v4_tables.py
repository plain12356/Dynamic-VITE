"""Tables of version 4: every method from the starting state that suits it best (scripts/collect_v4.py).

    python scripts/make_v4_tables.py          # main text: paper/table_summary.tex (+ results/v4_numbers.txt)
    python scripts/make_v4_tables.py --sm     # Supplemental Material: table_strong, table_ensembles, table_sm_scaling,
                                              #   table_sm_percost

For molecules, dynamic VITE uses the CCSD-ordered schedule, the targets are chemical accuracy and 1e-4, and every
adaptive method may use the CCSD information too: AVQITE and ADAPT-VQE with the cheaper of the default and the
CCSD-ordered schedule as pool, and ADAPT-type methods with the UCCSD pool started from the CCSD amplitudes.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import collect_v4 as C

ROOT = os.path.join(os.path.dirname(__file__), "..")
START_MARK = {"tilt": "t", "rhf": "r", "uhf": "u"}
SYSTEMS = [("mfim_12", r"Mixed-field Ising 1D, $N=12$"), ("mfim2d_3x3", r"Mixed-field Ising 2D, $3\times3$"),
           ("mfim2d_3x4", r"Mixed-field Ising 2D, $3\times4$"), ("hubbard_4", r"Hubbard, $L=4$"), ("hubbard_6", r"Hubbard, $L=6$"),
           ("h4_1.5", r"H$_4$, 1.5 \AA"), ("h4_2.0", r"H$_4$, 2.0 \AA"), ("lih_1.6", r"LiH, 1.6 \AA"), ("lih_3.0", r"LiH, 3.0 \AA"),
           ("h6_1.5", r"H$_6$, 1.5 \AA"),
           ("tfim1d_12", r"TFIM 1D, $N=12$"), ("tfim2d_3x3", r"TFIM 2D, $3\times3$"), ("tfim2d_3x4", r"TFIM 2D, $3\times4$")]
LAST_ABOVE = "h6_1.5"            # double line after this system
STRONG = {"spin": ["adapt_qubit", "tetris_qubit", "avqite_qubit"],
          "mol": ["adapt_qeb", "tetris_qeb", "tetris_uccsd", "tetris_uccsd_init", "avqite_qeb"],
          "hub": ["adapt_gsd", "tetris_gsd", "adapt_qeb", "tetris_qeb", "avqite_qeb"]}
NAMES = {"adapt_qubit": "ADAPT, qubit", "tetris_qubit": "TETRIS, qubit", "avqite_qubit": "AVQITE, qubit",
         "adapt_qeb": "ADAPT, QEB", "tetris_qeb": "TETRIS, QEB", "tetris_uccsd": "TETRIS, UCCSD",
         "tetris_uccsd_init": r"TETRIS, UCCSD$^{\rm i}$", "avqite_qeb": "AVQITE, QEB", "adapt_gsd": "ADAPT, GSD",
         "tetris_gsd": "TETRIS, GSD"}


def family(s):
    return "mol" if s.startswith(("h4", "lih", "h6")) else "hub" if s.startswith("hubbard") else "spin"


def dyn(s):
    return "dyn_ccsd" if family(s) == "mol" else "dyn"


def targets(s):
    return ("chem", 1e-4) if family(s) == "mol" else (1e-4, 1e-6)


def tlabel(t):
    return r"chem.\ acc." if t == "chem" else f"$10^{{{int(round(np.log10(t)))}}}$"


def sci(x):
    if x is None or not np.isfinite(x):
        return "--"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\!\\times\\!10^{{{int(e)}}}$"


def mark(start=None, method=""):
    m = START_MARK.get(start, "")
    if method.endswith("_ccsd"):
        m += "c"
    if method.endswith("_init"):
        m += "i"
    return f"$^{{\\rm {m}}}$" if m else ""


def rel(v, c0, start=None, method=""):
    if v is None:
        return ""
    if not np.isfinite(v) or c0 is None or not np.isfinite(c0):
        return "--"
    r = v / c0
    return (f"{r:.2f}" if r < 10 else f"{r:.0f}") + mark(start, method)


def best_of(s, methods, t):
    """(value, start, method) of the cheapest of `methods` at target t, or (None, None, None) if none was run."""
    vals = []
    for m in methods:
        v, st = C.best(s, m, t)
        if v is not None:
            vals.append((v, st, m))
    return min(vals, key=lambda x: x[0]) if vals else (None, None, None)


def columns(s):
    mol = family(s) == "mol"
    return {"avqite": ["avqite", "avqite_ccsd"] if mol else ["avqite"],
            "adapt": ["adapt", "adapt_ccsd"] if mol else ["adapt"],
            "uccsd": ["adapt_uccsd", "adapt_uccsd_init"] if mol else [],
            "strong": STRONG[family(s)]}


def summary():
    lines = [r"\begin{tabular}{llcccccccc}",
             r" & & \multicolumn{2}{c}{dynamic VITE} & \multicolumn{5}{c}{adaptive methods: circuits / dynamic VITE} & dyn.\ VITE \\",
             r"System & target & start & circuits & AVQITE & ADAPT & UCCSD & best stronger & \textbf{cheapest} & $\epsilon{=}0.1$ \\",
             r"\hline"]
    notes = []
    for k, (s, lab) in enumerate(SYSTEMS):
        cols = columns(s)
        for j, t in enumerate(targets(s)):
            c0, st0 = C.best(s, dyn(s), t)
            if c0 is None:
                continue
            cells, vals = [], []
            for key in ("avqite", "adapt", "uccsd", "strong"):
                v, st, m = best_of(s, cols[key], t)
                cells.append(rel(v, c0, st, m) if v is not None else "")
                if v is not None:
                    vals.append((v, m, st))
            ch = min(vals) if vals else None
            chs = ""
            if ch is not None:
                chs = rel(ch[0], c0)
                if np.isfinite(c0) and np.isfinite(ch[0]):
                    chs = r"\textbf{" + chs + "}"
            d1, _ = C.best(s, dyn(s).replace("dyn", "dyn01"), t, starts=[st0])
            stl = {"minus": r"$|{-}\rangle$", "tilt": "tilted", "neel": r"N\'eel", "rhf": "RHF", "uhf": "UHF", "hf": "RHF"}[st0]
            lines.append(f"{lab if j == 0 else ''} & {tlabel(t)} & {stl} & {sci(c0)} & " + " & ".join(cells)
                         + f" & {chs} & {rel(d1, c0)} \\\\")
            notes.append(f"{s} {t}: dyn {c0:.4g} ({st0}); cheapest {None if ch is None else round(ch[0] / c0, 3)} {ch[1:] if ch else ''}; "
                         + "; ".join(f"{key} {c}" for key, c in zip(("avqite", "adapt", "uccsd", "strong"), cells)))
        if k < len(SYSTEMS) - 1:
            lines.append(r"\hline" + (r"\hline" if s == LAST_ABOVE else ""))
    lines.append(r"\end{tabular}")
    return lines, notes


def starts_table():
    """For each system with alternative starts: every method's cost from each start, relative to dyn (best start), at 1e-4."""
    rows = [("mfim_12", ["minus", "tilt"]), ("mfim2d_3x3", ["minus", "tilt"]), ("mfim2d_3x4", ["minus", "tilt"]),
            ("tfim2d_3x3", ["minus", "tilt"]), ("tfim2d_3x4", ["minus", "tilt"]),
            ("hubbard_4", ["neel", "rhf", "uhf"]), ("hubbard_6", ["neel", "rhf", "uhf"])]
    lab = dict(SYSTEMS)
    stl = {"minus": r"$|{-}\rangle$", "tilt": "tilted", "neel": r"N\'eel", "rhf": "RHF", "uhf": "UHF"}
    out = [r"\begin{tabular}{llcccccc}",
           r"System & start & dyn.\ VITE & AVQITE & ADAPT & ADAPT$^\prime$ & TETRIS$^\prime$ & AVQITE$^\prime$ \\", r"\hline"]
    for k, (s, sts) in enumerate(rows):
        t = 1e-4
        c0, _ = C.best(s, "dyn", t)
        cols = ["dyn", "avqite", "adapt"] + ({"spin": ["adapt_qubit", "tetris_qubit", "avqite_qubit"],
                                              "hub": ["adapt_gsd", "tetris_gsd", "avqite_qeb"]}[family(s)])
        for j, st in enumerate(sts):
            cells = []
            for m in cols:
                g = C.groups(s, m, t)
                vals = [v[0] for kk, v in g.items() if kk[0] == st and kk[1] in ("", "v3")]
                cells.append(rel(min(vals), c0) if vals else "")
            out.append(f"{lab[s] if j == 0 else ''} & {stl[st]} & " + " & ".join(cells) + r" \\")
        if k < len(rows) - 1:
            out.append(r"\hline")
    out.append(r"\end{tabular}")
    return out


# ----------------------------------------------------------------------------- Supplemental Material tables
def strong_table():
    """Each stronger baseline from its best start: circuits relative to dynamic VITE and operators at both targets."""
    rows = ["mfim_12", "mfim2d_3x3", "mfim2d_3x4", "hubbard_4", "hubbard_6", "h4_1.5", "h4_2.0", "lih_1.6", "lih_3.0",
            "h6_1.5", "tfim1d_12", "tfim2d_3x3", "tfim2d_3x4"]
    lab = dict(SYSTEMS)
    out = [r"\begin{tabular}{llccccc}", r" & & & \multicolumn{2}{c}{first target} & \multicolumn{2}{c}{second target} \\",
           r"System & method & targets & circuits / dyn. & operators & circuits / dyn. & operators \\", r"\hline"]
    for k, s in enumerate(rows):
        first = True
        for m in STRONG[family(s)]:
            cells, any_ = [], False
            for t in targets(s):
                c0, _ = C.best(s, dyn(s), t)
                v, st = C.best(s, m, t)
                if v is None:
                    cells += ["", ""]
                    continue
                any_ = True
                g = C.groups(s, m, t)
                var = min((k for k in g if k[0] == st), key=lambda k: (g[k][0], k))[1]   # the variant best() chose
                rs = [r for r in C.records() if r["system"] == s and r["method"] == m and r["start"] == st
                      and r["variant"] == var and t in r["layers"]]
                seeded = [r for r in rs if r["seed"] is not None]
                rs = seeded if len(seeded) >= 3 else rs                                   # same runs as groups()
                ls = [r["layers"][t] for r in rs if r["layers"].get(t) is not None]
                cells += [rel(v, c0, st), (str(int(np.median(ls))) if ls and np.isfinite(v) else "--")]
            if not any_:
                continue
            tl = (r"chem., $10^{-4}$" if family(s) == "mol" else r"$10^{-4}$, $10^{-6}$") if first else ""
            out.append(f"{lab[s] if first else ''} & {NAMES[m]} & {tl} & " + " & ".join(cells) + r" \\")
            first = False
        if not first and k < len(rows) - 1:
            out.append(r"\hline")
    if out[-1] == r"\hline":
        out.pop()
    out.append(r"\end{tabular}")
    return out


def ensembles_table():
    """ADAPT-type entries that decide a comparison: median [min, max] over seeds, relative to dynamic VITE."""
    rows = [("mfim_12", "adapt", "tilt", "pool=minus", "ADAPT, schedule ($|{-}\\rangle$ pool)"),
            ("mfim_12", "tetris_qubit", "tilt", "v3", "TETRIS, qubit"), ("mfim_12", "tetris_qubit", "minus", "", "TETRIS, qubit"),
            ("mfim2d_3x3", "adapt", "tilt", "", "ADAPT, schedule"), ("mfim2d_3x3", "adapt", "minus", "", "ADAPT, schedule"),
            ("mfim2d_3x3", "tetris_qubit", "minus", "", "TETRIS, qubit"), ("mfim2d_3x3", "tetris_qubit", "tilt", "v3", "TETRIS, qubit"),
            ("mfim2d_3x3_hz0.1", "adapt", "minus", "", "ADAPT, schedule"), ("mfim2d_3x3_hz0.25", "adapt", "tilt", "", "ADAPT, schedule"),
            ("mfim2d_3x3_hz0.75", "adapt", "tilt", "", "ADAPT, schedule"), ("mfim2d_3x3_hz1", "adapt", "tilt", "", "ADAPT, schedule"),
            ("mfim2d_3x4", "adapt", "tilt", "", "ADAPT, schedule"), ("mfim2d_3x4", "tetris_qubit", "minus", "", "TETRIS, qubit"),
            ("mfim2d_3x4", "tetris_qubit", "tilt", "v3", "TETRIS, qubit"),
            ("hubbard_4", "adapt", "rhf", "", "ADAPT, schedule"), ("hubbard_6", "adapt", "rhf", "", "ADAPT, schedule"),
            ("h4_1.5", "adapt", "hf", "", "ADAPT, schedule"), ("h4_1.5", "adapt_uccsd", "hf", "", "ADAPT, UCCSD"),
            ("h4_1.5", "tetris_qeb", "hf", "", "TETRIS, QEB"), ("h4_1.5", "tetris_uccsd", "hf", "", "TETRIS, UCCSD"),
            ("h4_2.0", "adapt", "hf", "", "ADAPT, schedule"), ("h4_2.0", "adapt_uccsd", "hf", "", "ADAPT, UCCSD"),
            ("h4_2.0", "tetris_qeb", "hf", "", "TETRIS, QEB"), ("h4_2.0", "tetris_uccsd", "hf", "", "TETRIS, UCCSD"),
            ("lih_3.0", "adapt_uccsd", "hf", "", "ADAPT, UCCSD"), ("lih_3.0", "tetris_uccsd", "hf", "", "TETRIS, UCCSD"),
            ("lih_3.0", "adapt_ccsd", "hf", "", "ADAPT, CCSD-ordered schedule"),
            ("tfim1d_12", "adapt", "minus", "", "ADAPT, schedule"), ("tfim2d_3x3", "adapt", "minus", "", "ADAPT, schedule"),
            ("tfim2d_3x4", "adapt", "minus", "", "ADAPT, schedule")]
    lab = dict(SYSTEMS)
    for h in ("0.1", "0.25", "0.75", "1"):
        lab[f"mfim2d_3x3_hz{h}"] = rf"Mixed-field 2D, $3\times3$, $h_z={h}$"
    stl = {"minus": r"$|{-}\rangle$", "tilt": "tilted", "rhf": "RHF", "hf": "RHF"}
    out = [r"\begin{tabular}{lllccc}", r"System & method & start & seeds & first target & second target \\", r"\hline"]
    prev = None
    for s, m, st, var, name in rows:
        rs = [r for r in C.records() if r["system"] == s and r["method"] == m and r["start"] == st and r["variant"] == var
              and r["seed"] is not None]
        if len(rs) < 3:
            continue
        cells = []
        for t in targets(s):
            c0, _ = C.best(s, dyn(s), t)
            v = [r["cost"][t] / c0 for r in rs if t in r["cost"]]
            fin = [x for x in v if np.isfinite(x)]
            if c0 is None or not np.isfinite(c0) or len(fin) < len(v) / 2:
                cells.append("--")
            else:
                f = lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}"
                cells.append(f"{f(np.median(fin))} [{f(min(fin))}, {f(max(fin))}]")
        out.append(f"{lab[s] if s != prev else ''} & {name} & {stl[st]} & {len(rs)} & " + " & ".join(cells) + r" \\")
        prev = s
    out.append(r"\end{tabular}")
    return out


def scaling_table():
    """Mixed-field ring, N = 8 ... 16: dynamic VITE and the adaptive methods, each from its best start."""
    out = [r"\begin{tabular}{lcccccc}", r" & & dyn.\ VITE & ADAPT & TETRIS & ADAPT & AVQITE \\",
           r"$N$ & target & circuits & schedule & qubit & qubit & qubit \\", r"\hline"]
    for N in (8, 10, 12, 14, 16):
        s = f"mfim_{N}"
        for j, t in enumerate((1e-4, 1e-6)):
            c0, st0 = C.best(s, "dyn", t)
            cells = [sci(c0) + (r"$^{\rm t}$" if st0 == "tilt" else "")]
            for m in ("adapt", "tetris_qubit", "adapt_qubit", "avqite_qubit"):
                v, st = C.best(s, m, t)
                cells.append(rel(v, c0, st) if v is not None else "")
            out.append(f"{N if j == 0 else ''} & $10^{{{int(np.log10(t))}}}$ & " + " & ".join(cells) + r" \\")
        if N != 16:
            out.append(r"\hline")
    out.append(r"\end{tabular}")
    return out


def main():
    lines, notes = summary()
    open(os.path.join(ROOT, "paper", "table_summary.tex"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(ROOT, "results", "v4_numbers.txt"), "w").write("\n".join(notes) + "\n")
    print("\n".join(lines)); print(); print("\n".join(notes))


def write_sm():
    for nm, fn in (("table_strong.tex", strong_table), ("table_ensembles.tex", ensembles_table),
                   ("table_sm_scaling.tex", scaling_table), ("table_sm_percost.tex", starts_table)):
        txt = "\n".join(fn())
        open(os.path.join(ROOT, "paper", nm), "w").write(txt + "\n")
        print(txt)


if __name__ == "__main__":
    write_sm() if "--sm" in sys.argv else main()
