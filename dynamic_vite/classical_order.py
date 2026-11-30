"""Classically precomputed orders for molecular first-level schedules.

ccsd    : rank each class by the CCSD amplitudes of the determinants that G_c|HF> reaches
          (singles: |t1|; doubles: |t2 + t1 t1| in the antisymmetrized spin-orbital form).
entropy : rank each class by the summed single-orbital entropies of the spatial orbitals it touches,
          computed from the ground state (for these small molecules a converged DMRG gives the same state).
Classes that do not reach any single or double excitation of HF directly keep their original order
behind the ranked ones. Qubit 2p = alpha and 2p+1 = beta of molecular orbital p (interleaved), and the
Hartree-Fock reference occupies the lowest nel qubits.
"""
from __future__ import annotations
import numpy as np


def _dets_reached(L, psi0, n):
    w = L.mat @ np.asarray(psi0)
    idx = np.nonzero(np.abs(w) > 1e-12)[0]
    return idx


def ccsd_scores(S, sched, geometry, basis="sto-3g"):
    from pyscf import gto, scf, cc
    from pyscf.cc.addons import spatial2spin
    mol = gto.M(atom=geometry, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mycc = cc.CCSD(mf).run()
    t1 = spatial2spin(mycc.t1)            # (nocc_so, nvir_so), interleaved alpha/beta
    t2 = spatial2spin(mycc.t2)            # (o, o, v, v), antisymmetrized
    nel = mol.nelectron
    n = S.H.n
    ref = int(np.nonzero(np.abs(np.asarray(S.psi0)) > 0.5)[0][0])
    scores = []
    for L in sched:
        s = 0.0
        for k in _dets_reached(L, S.psi0, n):
            holes = [q for q in range(n) if (ref >> q) & 1 and not (k >> q) & 1]
            parts = [q for q in range(n) if (k >> q) & 1 and not (ref >> q) & 1]
            if len(holes) == 1:
                s += abs(t1[holes[0], parts[0] - nel])
            elif len(holes) == 2:
                i, j = holes; a, b = (p - nel for p in parts)
                s += abs(t2[i, j, a, b] + t1[i, a] * t1[j, b] - t1[i, b] * t1[j, a])
        scores.append(s)
    return scores, float(mycc.e_tot)


def orbital_entropies(gs, norb):
    """Single-orbital von Neumann entropies s_p from a statevector (qubits 2p, 2p+1 = orbital p)."""
    psi = np.asarray(gs)
    p2 = np.abs(psi) ** 2
    idx = np.arange(psi.size)
    s = np.zeros(norb)
    for p in range(norb):
        a = (idx >> (2 * p)) & 1
        b = (idx >> (2 * p + 1)) & 1
        # number-conserving state: the one-orbital RDM is diagonal in {0, up, down, updown}
        probs = np.array([p2[(a == 0) & (b == 0)].sum(), p2[(a == 1) & (b == 0)].sum(),
                          p2[(a == 0) & (b == 1)].sum(), p2[(a == 1) & (b == 1)].sum()])
        probs = probs[probs > 1e-15]
        s[p] = float(-(probs * np.log(probs)).sum())
    return s


def entropy_scores(S, sched):
    n = S.H.n
    s = orbital_entropies(S.gs, n // 2)
    scores = []
    for L in sched:
        qubits = {j for c, x, z in L.G.items() for j in range(n) if ((x >> j) & 1)}   # X or Y positions
        orbs = {q // 2 for q in qubits}
        reaches = len(_dets_reached(L, S.psi0, n)) > 0
        scores.append(sum(s[o] for o in orbs) if reaches else 0.0)
    return scores, s


def reorder(sched, entries, scores, K):
    ranked = sorted(range(len(sched)), key=lambda i: (-int(scores[i] > 0), -float(scores[i]), i))[:K]
    return [sched[i] for i in ranked], [entries[i] for i in ranked]


def ccsd_init_angles(S, pool, geometry, basis="sto-3g"):
    """{UCCSD pool operator name: CCSD amplitude}. Operator k of models2.uccsd_pool (name 'U<k>:...') is
    exp(theta (tau - tau^dagger)) with tau = a+_a a_i or a+_a a+_b a_j a_i (i < j, a < b, interleaved spin
    orbitals), so its UCC angle is t_i^a or the antisymmetrized t_ij^ab."""
    from pyscf import gto, scf, cc
    from pyscf.cc.addons import spatial2spin
    mol = gto.M(atom=geometry, basis=basis, verbose=0)
    mycc = cc.CCSD(scf.RHF(mol).run()).run()
    t1, t2 = spatial2spin(mycc.t1), spatial2spin(mycc.t2)
    nel, n = mol.nelectron, S.H.n
    occ, vir = list(range(nel)), list(range(nel, n))
    spin = lambda p: p % 2
    ops = []                                   # same enumeration as models2.uccsd_pool
    for i in occ:
        for a in vir:
            if spin(i) == spin(a):
                ops.append(("s", i, a))
    for i, j in [(i, j) for i in occ for j in occ if i < j]:
        for a, b in [(a, b) for a in vir for b in vir if a < b]:
            if sorted([spin(i), spin(j)]) == sorted([spin(a), spin(b)]):
                ops.append(("d", i, j, a, b))
    out = {}
    for L in pool:
        k = int(L.name.split(":")[0][1:]) - 1
        op = ops[k]
        out[L.name] = float(t1[op[1], op[2] - nel]) if op[0] == "s" else float(t2[op[1], op[2], op[3] - nel, op[4] - nel])
    return out
