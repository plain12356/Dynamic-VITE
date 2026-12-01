"""Make the TFIM dynamics figure and summarize the noiseless validation runs."""
from __future__ import annotations
import json, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL1 = 3.4
TARGET = 1e-6
EPS_TFIM = 0.9


def load(name):
    p = os.path.join(RES, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else []


def relerr(r):
    e = np.array(r["energy"])
    return np.maximum((e - r["E0"]) / abs(r["E0"]), 1e-16)


def cost_to(r, tol=TARGET, key="circuits"):
    e = relerr(r)
    hit = np.nonzero(e < tol)[0]
    return float(r[key][hit[0]]) if hit.size else np.nan


def tau_to(r, tol=TARGET):
    e = relerr(r)
    hit = np.nonzero(e < tol)[0]
    return float(r["tau"][hit[0]]) if hit.size else np.nan


# ----------------------------------------------------------------------------- Fig. 2: dynamics
def fig_dynamics(main, light):
    light = light or main
    sizes = sorted({r["n"] for r in main})
    show = [n for n in sizes if n in (8, 12, 16)] or sizes
    cmap = plt.get_cmap("viridis")
    col = {n: cmap(0.1 + 0.75 * i / max(len(sizes) - 1, 1)) for i, n in enumerate(sizes)}
    fig, ax = plt.subplots(3, 1, figsize=(COL1, 4.9), gridspec_kw=dict(hspace=0.42))
    for n in show:
        r = next(x for x in main if x["n"] == n)
        t = np.array(r["tau"])
        ax[0].semilogy(t, relerr(r), color=col[n], label=f"$N={n}$")
        rl = next(x for x in light if x["n"] == n)
        tl = np.array(rl["tau"]); zoom = tl <= 4.0
        rho = np.array(rl.get("rho_pre", rl["rho"]))
        ax[1].semilogy(tl[zoom], np.maximum(rho[zoom], 1e-16), color=col[n], lw=1.0, label=f"$N={n}$")
    # Open markers of different shape and decreasing size, so that coinciding points stay visible.
    marks = ["o", "s", "D", "^", "v", "x"]
    sizes_ms = np.linspace(7.5, 3.0, len(sizes))
    for i, n in enumerate(sizes):
        r = next(x for x in light if x["n"] == n)
        ev = [e for e in r["events"] if e[2].startswith("G") and e[2][1:].isdigit()]
        xs, ys = [int(e[2][1:]) for e in ev], [e[1] for e in ev]
        ax[2].plot(xs, ys, ls="-", lw=0.6, color=col[n], alpha=0.6, zorder=1)
        ax[2].plot(xs, ys, ls="none", marker=marks[i % len(marks)], ms=sizes_ms[i], mfc="none",
                   mec=col[n], mew=0.9, zorder=2 + i, label=f"$N={n}$")
    ax[1].axhline(EPS_TFIM, color="k", ls="--", lw=0.7)
    ax[1].text(3.98, EPS_TFIM * 1.35, rf"$\epsilon={EPS_TFIM}$", fontsize=7, ha="right")
    ax[0].set_ylabel(r"$(E-E_0)/|E_0|$"); ax[0].set_xlabel(r"imaginary time $\tau$")
    ax[0].legend(loc="upper right", frameon=False)
    ax[1].set_ylabel(r"$\rho$ tested by trigger"); ax[1].set_xlabel(r"$\tau$ (growth window)")
    ax[1].set_ylim(1e-6, 4.0); ax[1].set_xlim(0, 4.0)
    ax[2].set_xlabel(r"range $r$ of appended generator $G_r$")
    ax[2].set_ylabel(r"growth time $\tau_r$")
    ax[2].legend(frameon=False, ncol=2, loc="upper left", handlelength=1.2)
    for a, lab in zip(ax, "abc"):
        a.set_title(f"({lab})", loc="left", fontsize=8, pad=3)
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def write_validation_summary(main, bench):
    runs = main + bench
    rows = []
    for r in sorted(runs, key=lambda r: (r["n"], r["method"])):
        scr = r.get("by_kind", {})
        rows.append({"N": r["n"], "method": r["method"], "final_layers": r["n_layers"][-1],
                     "layers": " ".join(r["layers"]),
                     "growth_tau": ";".join(f"{e[1]:.1f}" for e in r["events"]),
                     "final_rel_error": relerr(r)[-1], "fidelity": r["fidelity"],
                     "circuits_to_1e-6": cost_to(r), "cnot_circuits_to_1e-6": cost_to(r, key="cnots"),
                     "tau_to_1e-6": tau_to(r), "total_circuits": r["circuits"][-1], "wall_s": r["wall"],
                     "M_circuits": scr.get("M", 0), "V_circuits": scr.get("V", 0),
                     "H2_circuits": scr.get("H2", 0), "E_circuits": scr.get("energy", 0)})
    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    eps = load("eps")
    if eps:
        with open(os.path.join(RES, "eps.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["eps", "N", "final_layers", "growth_tau", "final_rel_error", "circuits_to_1e-6", "tau_to_1e-6"])
            for r in sorted(eps, key=lambda r: r["params"]["eps"]):
                w.writerow([r["params"]["eps"], r["n"], r["n_layers"][-1],
                            ";".join(f"{e[1]:.1f}" for e in r["events"]), relerr(r)[-1], cost_to(r), tau_to(r)])


if __name__ == "__main__":
    main, bench = load("main"), load("bench")
    if main:
        fig_dynamics(main, load("lightcone"))
    if main and bench:
        write_validation_summary(main, bench)
