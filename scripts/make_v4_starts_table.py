"""Supplemental table of the candidate starting states: relative energy error, overlap with the ground state,
and the relative residual rho at tau = 0 with all first-level layers (version 4).

    python scripts/make_v4_starts_table.py     # -> paper/table_sm_starts.tex
"""
from __future__ import annotations
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ[_v] = "1"
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from dynamic_vite.systems import get_system
import run_mfim as RM

ROOT = os.path.join(os.path.dirname(__file__), "..")


def rho0(Hm, psi, layers):
    psi = np.asarray(psi)
    E = np.vdot(psi, Hm @ psi).real
    r = Hm @ psi - E * psi
    var = np.vdot(r, r).real
    T = []
    for L in layers:
        t = -1j * (L.mat @ psi)
        T.append(t - np.vdot(psi, t) * psi)
    T = np.array(T)
    M = np.real(T.conj() @ T.T); V = -np.real(T.conj() @ r)
    w, U = np.linalg.eigh(M); keep = w > 1e-6 * w.max()
    return max(0.0, 1 - V @ ((U[:, keep] / w[keep]) @ U[:, keep].T) @ V / var)


def row(Hm, E0, gs, psi0, l1):
    psi0 = np.asarray(psi0)
    return ((np.vdot(psi0, Hm @ psi0).real - E0) / abs(E0), abs(np.vdot(gs, psi0)), rho0(Hm, psi0, l1))


def main():
    stl = {"minus": r"$|{-}\rangle^{\otimes N}$", "tilt": "tilted", "": None, "rhf": "RHF", "uhf": "UHF"}
    rows = []
    for st in ("minus", "tilt"):
        H, Hm, E0, gs, psi0, sched, ent = RM.system(12, start=st)
        rows.append((r"Mixed-field Ising 1D, $N=12$", stl[st], row(Hm, E0, gs, psi0, [L for L, e in zip(sched, ent) if e.level == 1])))
    lab = {"tfim2d_3x3": r"TFIM 2D, $3\times3$", "tfim2d_3x4": r"TFIM 2D, $3\times4$",
           "mfim2d_3x3": r"Mixed-field 2D, $3\times3$", "mfim2d_3x4": r"Mixed-field 2D, $3\times4$",
           "mfim2d_3x3_hz0.1": r"Mixed-field 2D, $3\times3$, $h_z=0.1$", "mfim2d_3x3_hz0.25": r"\quad $h_z=0.25$",
           "mfim2d_3x3_hz0.75": r"\quad $h_z=0.75$", "mfim2d_3x3_hz1": r"\quad $h_z=1$",
           "hubbard_4": r"Hubbard, $L=4$", "hubbard_6": r"Hubbard, $L=6$", "h4_1.5": r"H$_4$, 1.5 \AA", "h4_2.0": r"H$_4$, 2.0 \AA",
           "lih_1.6": r"LiH, 1.6 \AA", "lih_3.0": r"LiH, 3.0 \AA", "h6_1.5": r"H$_6$, 1.5 \AA"}
    plan = [(n, ["", "@tilt"]) for n in ("mfim2d_3x3", "mfim2d_3x4", "tfim2d_3x3", "tfim2d_3x4", "mfim2d_3x3_hz0.1",
                                          "mfim2d_3x3_hz0.25", "mfim2d_3x3_hz0.75", "mfim2d_3x3_hz1")]
    plan += [(n, ["", "@rhf", "@uhf"]) for n in ("hubbard_4", "hubbard_6")]
    plan += [(n, [""]) for n in ("h4_1.5", "h4_2.0", "lih_1.6", "lih_3.0", "h6_1.5")]
    for n, sts in plan:
        for st in sts:
            S, Hm, sched, ent, g, _ = get_system(n + st)
            l1 = [L for L, e in zip(sched, ent) if e.level == 1]
            if n.startswith(("lih", "h6")):          # first-level classes beyond the kept K are not needed for rho(0) here
                S2, _, sched2, ent2, _, _ = get_system(n, 1000)
                l1 = [L for L, e in zip(sched2, ent2) if e.level == 1]
            name = st[1:] if st else ("neel" if n.startswith("hubbard") else ("hf" if n.startswith(("h4", "lih", "h6")) else "minus"))
            sl = {"neel": r"N\'eel", "hf": "RHF"}.get(name, stl.get(name, name))
            rows.append((lab[n], sl, row(Hm, S.E0, S.gs, S.psi0, l1)))
            print(n + st, rows[-1][2], flush=True)
    out = [r"\begin{tabular}{llccc}", r"System & start & $(E_{\rm start}-E_0)/|E_0|$ & overlap & $\rho(\tau=0)$ \\", r"\hline"]
    prev = None
    for lab_, sl, (e, o, r) in rows:
        if prev is not None and lab_ != prev:
            out.append(r"\hline" if not lab_.startswith(r"\quad") else "")
        rs = "0" if r < 1e-10 else f"${r:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}$"
        out.append(f"{lab_ if lab_ != prev else ''} & {sl} & {e:.4f} & {o:.3f} & {rs} \\\\")
        prev = lab_
    out = [x for x in out if x != ""]
    out.append(r"\end{tabular}")
    open(os.path.join(ROOT, "paper", "table_sm_starts.tex"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
