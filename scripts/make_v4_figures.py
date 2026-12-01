"""Figures of version 4: every method from its best starting state (scripts/collect_v4.py).

    python scripts/make_v4_figures.py     # -> paper/figures/fig_models.pdf, fig_hzscan.pdf, fig_breakdown.pdf

For each method the start (and pool variant) with the lowest cost to reach the panel's target is used, and
of a seeded ensemble the run with the median cost is drawn.
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import collect_v4 as C
from make_v4_tables import STRONG, family

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2, "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
COL = {"dyn": "#0072B2", "avqite": "#CC79A7", "adapt": "#D55E00", "adapt_uccsd": "#8B4513", "strong": "#009E73"}
START = {"minus": r"$|{-}\rangle$", "tilt": "tilted", "neel": "Néel", "rhf": "RHF", "uhf": "UHF", "hf": "HF"}


def representative(system, method, target, need_bk=False):
    g = C.groups(system, method, target)
    if not g:
        return None, None
    order = sorted(g, key=lambda k: (g[k][0], k))
    for key in order:                       # cheapest start/variant that has stored trajectories
        rs = [r for r in C.records() if r["system"] == system and r["method"] == method
              and (r["start"], r["variant"]) == key and "traj" in r and (r.get("bk") is not None or not need_bk)]
        if not rs:
            continue
        seeded = [r for r in rs if r["seed"] is not None]
        use = seeded if len(seeded) >= 3 else rs
        use = sorted(use, key=lambda r: (r["cost"][target], str(r["seed"])))
        fin = [r for r in use if np.isfinite(r["cost"][target])]
        pick = fin[(len(fin) - 1) // 2] if fin else use[0]
        return pick, key[0]
    return None, None


def best_strong_method(system, target):
    vals = [(C.best(system, m, target)[0], m) for m in STRONG[family(system)]]
    vals = [v for v in vals if v[0] is not None]
    return min(vals)[1] if vals else None


def fig_models():
    """All thirteen systems. Lattice models: target 1e-4. Molecules: target chemical accuracy; dynamic VITE with the
    CCSD-ordered schedule (solid) and with the default schedule (dashed)."""
    panels = [("tfim1d_12", "TFIM 1D, $N=12$"), ("mfim_12", "Mixed-field Ising 1D, $N=12$"),
              ("tfim2d_3x3", r"TFIM 2D, $3\times3$"), ("tfim2d_3x4", r"TFIM 2D, $3\times4$"),
              ("mfim2d_3x3", r"Mixed-field Ising 2D, $3\times3$"), ("mfim2d_3x4", r"Mixed-field Ising 2D, $3\times4$"),
              ("hubbard_4", "Hubbard, $L=4$"), ("hubbard_6", "Hubbard, $L=6$"), ("h4_1.5", "H$_4$, 1.5 Å"),
              ("h4_2.0", "H$_4$, 2.0 Å"), ("lih_1.6", "LiH, 1.6 Å"), ("lih_3.0", "LiH, 3.0 Å"), ("h6_1.5", "H$_6$, 1.5 Å")]
    fig, axs = plt.subplots(5, 3, figsize=(7.0, 7.2), gridspec_kw=dict(wspace=0.30, hspace=0.68, top=0.97))
    names = {"dyn": "dynamic VITE", "dyn_def": "dynamic VITE, default order (molecules)",
             "avqite": "AVQITE (schedule pool)", "adapt": "ADAPT-VQE (schedule pool)",
             "adapt_uccsd": "ADAPT-VQE (UCCSD pool)", "strong": "best stronger baseline"}
    letters = "abcdefghijklm"
    for ax, (s, lab), pl in zip(axs.flat, panels, letters):
        mol = s.startswith(("h4", "lih", "h6"))
        t = "chem" if mol else 1e-4
        ms = [("avqite", "avqite"), ("adapt", "adapt")]
        if mol:          # schedule pool: the cheaper of the default and the CCSD-ordered schedule
            pick = lambda m: min((m, m + "_ccsd"), key=lambda q: (C.best(s, q, t)[0] if C.best(s, q, t)[0] is not None else np.inf))
            ms = [("avqite", pick("avqite")), ("adapt", pick("adapt")), ("adapt_uccsd", "adapt_uccsd")]
        sm = best_strong_method(s, t)
        if sm:
            ms.append(("strong", sm))
        if mol:
            ms += [("dyn_def", "dyn"), ("dyn", "dyn_ccsd")]
        else:
            ms.append(("dyn", "dyn"))
        info = []
        for key, m in ms:
            r, st = representative(s, m, t)
            if r is None:
                continue
            c, e = r["traj"]
            ls = (0, (1.2, 1.2)) if key == "strong" else ((0, (4, 2)) if key == "dyn_def" else "-")
            ax.loglog(np.maximum(c, 1), e, color=COL["dyn" if key == "dyn_def" else key],
                      lw=1.6 if key == "dyn" else (1.1 if key == "dyn_def" else 1.0), ls=ls, label=names[key])
            info.append((key, st))
        if mol:
            ax.axhline(1e-4, color="0.85", lw=0.5, zorder=0)
            ax.axhline(_chem_rel(s), color="0.6", lw=0.6, ls=":", zorder=0)
        else:
            ax.axhline(t, color="0.75", lw=0.5, zorder=0)
        ax.set_ylim(1e-9, 2)
        ax.set_title(f"({pl}) {lab}", loc="left", fontsize=7.5, pad=3)
        dst = dict(info).get("dyn")
        if dst:
            txt = "dyn. VITE: CCSD order" if mol else f"dyn. VITE from {START[dst]}"
            ax.text(0.04, 0.04, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.8, color=COL["dyn"])
        if pl in "adgjm":
            ax.set_ylabel(r"$(E-E_0)/|E_0|$")
        if pl in "klm":
            ax.set_xlabel("cumulative circuits")
    h, l = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    for ax in axs.flat[len(panels):]:
        ax.axis("off")
    axs.flat[len(panels)].legend(h, l, frameon=False, loc="center left", fontsize=6.6, bbox_to_anchor=(0.0, 0.5))
    fig.savefig(os.path.join(FIG, "fig_models.pdf"))
    plt.close(fig)


def _chem_rel(s):
    """Chemical accuracy (1.6 mHa) as a relative error for molecule s."""
    import json
    for f in ("molecules.json",):
        for r in json.load(open(os.path.join(ROOT, "results", f))):
            if r["system"] in (s, s + "_ccsd"):
                return 0.0016 / abs(r["E0"])
    return np.nan


def fig_hzscan():
    hz = [0, 0.1, 0.25, 0.5, 0.75, 1.0]
    name = lambda h: "tfim2d_3x3" if h == 0 else ("mfim2d_3x3" if h == 0.5 else f"mfim2d_3x3_hz{h:g}")
    ms = [("avqite", "AVQITE (schedule)", "#CC79A7", "o"), ("adapt", "ADAPT-VQE (schedule)", "#D55E00", "s"),
          ("tetris_qubit", "TETRIS-ADAPT-VQE (qubit)", "#009E73", "^"), ("avqite_qubit", "AVQITE (qubit)", "#56B4E9", "v")]
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, t, pl in zip(axs, (1e-4, 1e-6), "ab"):
        ax.axhline(1, color="#0072B2", lw=1.4, label="dynamic VITE")
        for m, lab, c, mk in ms:
            y = []
            for h in hz:
                c0 = C.best(name(h), "dyn", t)[0]
                v = C.best(name(h), m, t)[0]
                y.append(v / c0 if (v is not None and c0 and np.isfinite(c0)) else np.nan)
            y = np.array(y, float)
            fin = np.isfinite(y)
            ax.semilogy(np.array(hz)[fin], y[fin], marker=mk, ms=3, color=c, lw=0.9, label=lab)
            miss = ~fin
            if miss.any():
                ax.semilogy(np.array(hz)[miss], np.full(miss.sum(), 60.0), marker=mk, ms=3, color=c, ls="none", mfc="none")
        ax.set_xlabel("$h_z$")
        ax.set_title(f"({pl}) target $10^{{{int(np.log10(t))}}}$", loc="left", fontsize=7.5, pad=3)
    axs[0].set_ylabel("circuits / dynamic VITE")
    axs[0].set_ylim(0.05, 100)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.savefig(os.path.join(FIG, "fig_hzscan.pdf"))
    plt.close(fig)




def fig_breakdown(t=1e-4):
    """Where the circuits go up to the first crossing of t, every method from its best start (Supplemental Material)."""
    import csv
    from make_advantage_figures import CATS
    systems = [("tfim2d_3x3", r"TFIM 2D, $3\times3$", ["dyn", "avqite", "adapt", "tetris_qubit", "avqite_qubit"]),
               ("mfim2d_3x3", r"Mixed-field 2D, $3\times3$", ["dyn", "avqite", "adapt", "tetris_qubit", "avqite_qubit"]),
               ("mfim2d_3x4", r"Mixed-field 2D, $3\times4$", ["dyn", "avqite", "adapt", "tetris_qubit", "avqite_qubit"]),
               ("h4_2.0", "H$_4$, 2.0 Å", ["dyn_ccsd", "avqite", "adapt", "adapt_uccsd", "tetris_uccsd_init", "avqite_qeb"]),
               ("hubbard_4", "Hubbard, $L=4$", ["dyn", "avqite", "adapt", "tetris_gsd", "adapt_gsd"])]
    lab = {"dyn": "dynamic VITE", "dyn_ccsd": "dyn. VITE, CCSD order", "tetris_uccsd_init": "TETRIS, UCCSD, CCSD init", "avqite": "AVQITE", "adapt": "ADAPT-VQE", "adapt_uccsd": "ADAPT, UCCSD",
           "tetris_qubit": "TETRIS, qubit", "avqite_qubit": "AVQITE, qubit", "tetris_qeb": "TETRIS, QEB",
           "avqite_qeb": "AVQITE, QEB", "tetris_gsd": "TETRIS, GSD", "adapt_gsd": "ADAPT, GSD"}
    short = {"minus": "", "tilt": " (t)", "rhf": " (r)", "uhf": " (u)", "neel": "", "hf": ""}
    nrows = sum(len(m) for _, _, m in systems)
    fig, axs = plt.subplots(len(systems), 1, figsize=(3.4, 0.62 * nrows / 3 + 0.5 * len(systems)),
                            gridspec_kw=dict(hspace=0.75, top=0.955))
    rows = []
    for ax, (s, slab, ms) in zip(axs, systems):
        c0 = C.best(s, ms[0], t)[0]
        yl = []
        for j, m in enumerate(ms):
            r, st = representative(s, m, t, need_bk=True)
            yl.append(lab[m] + (short.get(st, "") if st else ""))
            if r is None or r.get("bk") is None or not np.isfinite(r["cost"][t]):
                ax.text(0.01, j, "target not reached" if r is not None else "not run", va="center", fontsize=6.5, color="0.35")
                rows.append([s, m, st, np.nan] + [np.nan] * len(CATS))
                continue
            c, e = r["traj"]
            i = int(np.nonzero(e < t)[0][0])
            bk = r["bk"][i]
            tot = sum(bk.values())
            left, fr = 0.0, []
            for kinds, clab, col in CATS:
                v = sum(bk.get(k, 0.0) for k in kinds) / tot
                fr.append(v)
                if v > 0:
                    ax.barh(j, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=1.0)
                left += v
            x = tot / c0
            ax.text(1.03, j, f"{x:.2g}×" if x < 10 else f"{x:.0f}×", va="center", fontsize=6.8)
            rows.append([s, m, st, x] + fr)
        ax.set_yticks(range(len(ms)), yl, fontsize=6.6)
        ax.invert_yaxis(); ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100%"] if ax is axs[-1] else [])
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(slab, loc="left", fontsize=7.5, pad=2)
    axs[-1].set_xlabel(r"share of circuits up to relative error $10^{-4}$")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in CATS]
    fig.legend(handles, [l for _, l, _ in CATS], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               fontsize=6.5, handlelength=1.2, columnspacing=0.8)
    fig.text(1.0, 0.995, "cost vs\ndynamic", ha="right", va="bottom", fontsize=6.5, color="0.3", transform=fig.transFigure)
    fig.savefig(os.path.join(FIG, "fig_breakdown.pdf"))
    plt.close(fig)
    with open(os.path.join(ROOT, "results", "breakdown_v4.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["system", "method", "start", "cost_over_dyn"] + [l for _, l, _ in CATS]); w.writerows(rows)
    for row in rows:
        print(row[0], row[1], row[2], *(f"{x:.2f}" if isinstance(x, float) and np.isfinite(x) else x for x in row[3:]))


if __name__ == "__main__":
    fig_models()
    fig_hzscan()
    fig_breakdown()
