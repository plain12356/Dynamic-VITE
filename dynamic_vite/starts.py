"""Alternative starting states and their parent Hamiltonians (version 4).

Every method is run from each candidate starting state and is reported from the one that suits it
best. Dynamic VITE needs a parent H0 whose ground state is the start, so each start comes with one:

spin models (H = J sum ZZ + hx sum X + hz sum Z, uniform):
  'minus' : |->^N, parent |hx| sum X (the original reference).
  'tilt'  : the lowest-energy uniform product state, each spin along the Bloch vector
            b = (sin th, 0, cos th) that minimizes <H>; parent -|hx| sum_i (b_x X_i + b_z Z_i).
            A classical one-parameter optimization; no circuits are charged for it.
Hubbard chains (block ordering, Jordan-Wigner):
  'neel'  : Neel product state, parent = staggered field (the original reference).
  'rhf'   : restricted Hartree-Fock determinant. At half filling its orbitals are the tight-binding
            orbitals, so the parent is the hopping term T and the start is its ground state.
  'uhf'   : unrestricted (antiferromagnetic) Hartree-Fock determinant; parent = the UHF mean-field
            Hamiltonian sum_s (F_s - mu_s) with mu_s between the highest occupied and lowest empty level.
A determinant is not a product state of qubits; it is prepared by a fixed Givens-rotation circuit of
depth O(L), computed classically and charged no measurement circuits, as for the product states.
"""
from __future__ import annotations
import numpy as np
from .paulis import PauliSum, label_to_masks


# ----------------------------------------------------------------------------- spin models
def _term_value(x, z, n, bx, bz):
    v = 1.0
    for j in range(n):
        xj, zj = (x >> j) & 1, (z >> j) & 1
        if xj and zj:
            return 0.0          # <Y> = 0 for a real Bloch vector in the XZ plane
        if xj:
            v *= bx
        elif zj:
            v *= bz
    return v


def product_energy(H: PauliSum, th: float) -> float:
    bx, bz = np.sin(th), np.cos(th)
    return float(sum(np.real(c) * _term_value(x, z, H.n, bx, bz) for c, x, z in H.items()))


def best_tilt(H: PauliSum):
    """Global minimum of the uniform product-state energy over the Bloch angle th in (-pi, pi]."""
    from scipy.optimize import minimize_scalar
    grid = np.linspace(-np.pi, np.pi, 1441)
    e = np.array([product_energy(H, t) for t in grid])
    best = None
    for i in np.argsort(e)[:6]:
        r = minimize_scalar(lambda t: product_energy(H, t), bounds=(grid[i] - 0.01, grid[i] + 0.01),
                            method="bounded", options=dict(xatol=1e-12))
        # degenerate minima (hz = 0): keep the one with <Z> > 0, deterministically
        cand = (round(r.fun, 10), -np.cos(r.x), r.x)
        if best is None or cand < best:
            best = cand
    return float(best[2]), float(best[0])


def tilted_state(n, th):
    s = np.array([np.cos(th / 2), np.sin(th / 2)])      # <Z> = cos th, <X> = sin th
    v = np.array([1.0])
    for _ in range(n):
        v = np.kron(s, v)
    return v.astype(complex)


def tilted_parent(n, th, h):
    H0 = PauliSum(n)
    bx, bz = np.sin(th), np.cos(th)
    for i in range(n):
        if abs(bx) > 1e-14:
            H0.add(-abs(h) * bx, *label_to_masks({i: "X"}))
        if abs(bz) > 1e-14:
            H0.add(-abs(h) * bz, *label_to_masks({i: "Z"}))
    return H0


def tilt_start(H: PauliSum, h: float):
    """-> (psi0, H0, th, E_product)."""
    th, e = best_tilt(H)
    return tilted_state(H.n, th), tilted_parent(H.n, th, h), th, e


# ----------------------------------------------------------------------------- Hubbard chains
def _quadratic(L, F_up, F_dn):
    """sum_s sum_ij F_s[i, j] a+_{i s} a_{j s} in Jordan-Wigner, block ordering (up i -> i, down i -> L + i)."""
    import openfermion as of
    from .models2 import _qubitop_to_paulisum
    op = of.FermionOperator()
    for off, F in ((0, F_up), (L, F_dn)):
        for i in range(L):
            for j in range(L):
                if abs(F[i, j]) > 1e-12:
                    op += of.FermionOperator(((off + i, 1), (off + j, 0)), float(F[i, j]))
    return _qubitop_to_paulisum(of.jordan_wigner(op), 2 * L)


def _hopping(L, t):
    T = np.zeros((L, L))
    for i in range(L - 1):
        T[i, i + 1] = T[i + 1, i] = -t
    return T


def hubbard_start(S, kind):
    """-> (psi0, H0, E_mean_field_determinant) for kind in {'rhf', 'uhf'}."""
    from .models2 import sector_ground
    L, t, U = S.extra["L"], S.extra["t"], S.extra["U"]
    T = _hopping(L, t)
    if kind == "rhf":
        Fu = Fd = T
    else:
        nu = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(L)])       # Neel guess
        nd = 1 - nu
        for _ in range(2000):
            wu, Cu = np.linalg.eigh(T + U * np.diag(nd))
            wd, Cd = np.linalg.eigh(T + U * np.diag(nu))
            nu_new = (Cu[:, :L // 2] ** 2).sum(1)
            nd_new = (Cd[:, :L // 2] ** 2).sum(1)
            if max(abs(nu_new - nu).max(), abs(nd_new - nd).max()) < 1e-13:
                break
            nu, nd = 0.5 * nu + 0.5 * nu_new, 0.5 * nd + 0.5 * nd_new
        Fu, Fd = T + U * np.diag(nd), T + U * np.diag(nu)
    mu = []
    for F in (Fu, Fd):
        w = np.linalg.eigvalsh(F)
        mu.append(0.5 * (w[L // 2 - 1] + w[L // 2]))
    H0 = _quadratic(L, Fu - mu[0] * np.eye(L), Fd - mu[1] * np.eye(L))
    H0m = H0.to_sparse().tocsr()
    _, psi0 = sector_ground(H0m, S.psi0, S.sector_masks)      # same particle-number sector as Neel
    Hm = S.H.to_sparse().tocsr()
    e = float(np.real(np.vdot(psi0, Hm @ psi0)))
    return psi0, H0, e
