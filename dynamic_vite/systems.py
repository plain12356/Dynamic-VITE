"""Benchmark systems used in the paper, with their schedules (cached per process)."""
from __future__ import annotations
from functools import lru_cache
from .models2 import tfim_2d, hubbard_chain, molecule, finalize, uccsd_pool
from .schedule_general import general_schedule, symmetry_group

SCHED_LEN = {"tfim2d_3x3": 40, "tfim2d_3x4": 40, "mfim2d_3x3": 40, "mfim2d_3x4": 40, "hubbard_4": 40, "hubbard_6": 80, "hubbardT_4": 40,
             "hubbardT_6": 40, "h4_1.5": 40, "h4_2.0": 40, "lih_1.6": 80, "lih_3.0": 80, "h6_1.5": 160}


def _mp2_order(S, Hm, sched, entries, K):
    """Order first-level classes by their second-order energy estimate on the reference,
    sum_k |<k|H|ref>|^2 / (<k|H0|k> - <ref|H0|ref>) over the determinants k that G_c|ref> reaches,
    and keep the first K (paper, Sec. II C, molecular schedule)."""
    import numpy as np
    psi = np.asarray(S.psi0)
    Hpsi = Hm @ psi
    h0 = np.real(S.H0.to_sparse().diagonal())
    e_ref = float(np.real(np.vdot(psi, h0 * psi)))
    score = []
    for L in sched:
        w = L.mat @ psi
        k = np.nonzero(np.abs(w) > 1e-12)[0]
        d = h0[k] - e_ref
        ok = d > 1e-12
        score.append(float(np.sum(np.abs(Hpsi[k[ok]]) ** 2 / d[ok])))
    idx = sorted(range(len(sched)), key=lambda i: -score[i])[:K]
    return [sched[i] for i in idx], [entries[i] for i in idx]


def geometry(base):
    """Geometry of a molecular system name ('h4_1.5', 'h6_1.5', 'lih_3.0')."""
    kind_, R = base.split("_")[:2]
    R = float(R)
    return ([("H", (0, 0, i * R)) for i in range(4)] if kind_ == "h4"
            else [("H", (0, 0, i * R)) for i in range(6)] if kind_ == "h6"
            else [("Li", (0, 0, 0)), ("H", (0, 0, R))])


@lru_cache(maxsize=None)
def get_system(name: str, sched_len: int | None = None):
    if name.endswith(("_ccsd", "_ent")):        # molecular schedule ordered by classical precomputation
        from .classical_order import ccsd_scores, entropy_scores, reorder
        base, how = name.rsplit("_", 1)
        S, Hm, sched, entries, g, ucc = get_system(base, 1000)
        lev1 = [(L, e) for L, e in zip(sched, entries) if e.level == 1]
        sc, en = [x[0] for x in lev1], [x[1] for x in lev1]
        K = sched_len or SCHED_LEN.get(base, 40)
        kind_, R = base.split("_")
        R = float(R)
        geom = ([("H", (0, 0, i * R)) for i in range(4)] if kind_ == "h4"
                else [("H", (0, 0, i * R)) for i in range(6)] if kind_ == "h6"
                else [("Li", (0, 0, 0)), ("H", (0, 0, R))])
        scores = ccsd_scores(S, sc, geom)[0] if how == "ccsd" else entropy_scores(S, sc)[0]
        sched2, entries2 = reorder(sc, en, scores, K)
        return S, Hm, sched2, entries2, g, ucc
    if name.endswith("_mp2"):                   # molecular schedule ordered by second-order energy estimate
        base = name[:-4]
        S, Hm, sched, entries, g, ucc = get_system(base, 1000)
        lev1 = [(L, e) for L, e in zip(sched, entries) if e.level == 1]
        K = sched_len or SCHED_LEN.get(base, 40)
        sched2, entries2 = _mp2_order(S, Hm, [x[0] for x in lev1], [x[1] for x in lev1], K)
        return S, Hm, sched2, entries2, g, ucc
    """name: 'tfim2d_3x3', 'tfim2d_3x4', 'hubbard_4', 'hubbard_6', 'h4_1.5', 'h4_2.0', optionally with a
    starting state '@tilt' (spin models), '@rhf' or '@uhf' (Hubbard); see dynamic_vite/starts.py."""
    base, _, start = name.partition("@")
    kind, par = base.split("_", 1)
    order = "support"
    if kind == "tfim2d":
        Lx, Ly = map(int, par.split("x"))
        S = tfim_2d(Lx, Ly)
    elif kind == "mfim2d":                      # 'mfim2d_3x3' (h_z = 0.5) or 'mfim2d_3x3_hz0.25'
        lat, _, hzs = par.partition("_hz")
        Lx, Ly = map(int, lat.split("x"))
        S = tfim_2d(Lx, Ly, hz=float(hzs) if hzs else 0.5)
    elif kind in ("hubbard", "hubbardT"):
        S = hubbard_chain(int(par), U=4.0)
    elif kind == "h4":
        R = float(par)
        S = molecule([("H", (0, 0, i * R)) for i in range(4)], name=f"H4_{R:g}")
        order = "weight"
    elif kind == "h6":                          # 'h6_<R>': linear H6 chain, STO-3G, 12 qubits
        R = float(par)
        S = molecule([("H", (0, 0, i * R)) for i in range(6)], name=f"H6_{R:g}")
        order = "weight"
    elif kind == "lih":                         # 'lih_<R>': LiH at bond length R (Angstrom), STO-3G, 12 qubits
        R = float(par)
        S = molecule([("Li", (0, 0, 0)), ("H", (0, 0, R))], name=f"LiH_{R:g}")
        order = "weight"
    else:
        raise ValueError(name)
    if start:
        from . import starts
        if start == "tilt" and kind in ("tfim2d", "mfim2d"):
            S.psi0, S.H0, th, e = starts.tilt_start(S.H, S.extra["h"])
            S.extra.update(theta=th, E_start=e)
        elif start in ("rhf", "uhf") and kind == "hubbard":
            S.psi0, S.H0, e = starts.hubbard_start(S, start)
            S.extra.update(E_start=e)
        else:
            raise ValueError(name)
        S.name += "@" + start
    Hm = finalize(S)
    G, gens = symmetry_group(S.H, S.H0, S.candidate_gens) if S.candidate_gens else ([tuple(range(S.H.n))], [])
    K = sched_len or SCHED_LEN.get(base, 40)
    grouping = S.extra.get("grouping") if kind == "hubbardT" else None
    sched, entries = general_schedule(S.H, S.H0, G, merge_u1=S.merge_u1, max_layers=K,
                                      return_entries=True, order=order, grouping=grouping)
    pool_ucc = uccsd_pool(S.extra["nel"], S.H.n) if kind in ("h4", "lih", "h6") else None
    return S, Hm, sched, entries, len(G), pool_ucc
