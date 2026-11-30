"""Starting states of version 4: each start is the ground state of its parent, and the Hubbard pools conserve N_up, N_dn."""
import numpy as np
from dynamic_vite.models2 import tfim_2d, hubbard_chain
from dynamic_vite import starts
from dynamic_vite.pools import gsd_pool, qeb_pool


def _is_ground(H0, psi, masks=None):
    m = H0.to_sparse().toarray()
    e = np.vdot(psi, m @ psi).real
    if masks:
        dim = m.shape[0]
        ref = int(np.argmax(np.abs(psi)))
        keep = np.ones(dim, bool)
        for k in masks:
            pc = np.array([bin(i & k).count("1") for i in range(dim)])
            keep &= pc == bin(ref & k).count("1")
        m = m[np.ix_(keep, keep)]
    return abs(e - np.linalg.eigvalsh(m)[0]) < 1e-9


def test_tilted_state_is_ground_state_of_parent():
    S = tfim_2d(3, 3, hz=0.5)
    psi, H0, th, e = starts.tilt_start(S.H, S.extra["h"])
    assert _is_ground(H0, psi)
    Hm = S.H.to_sparse()
    assert abs(np.vdot(psi, Hm @ psi).real - e) < 1e-9          # analytic product energy matches
    for t in np.linspace(-np.pi, np.pi, 50):                     # global minimum over the Bloch angle
        assert starts.product_energy(S.H, t) >= e - 1e-12


def test_hubbard_mean_field_starts():
    S = hubbard_chain(4)
    for kind in ("rhf", "uhf"):
        psi, H0, e = starts.hubbard_start(S, kind)
        assert _is_ground(H0, psi, S.sector_masks)
    e_rhf = starts.hubbard_start(S, "rhf")[2]
    e_uhf = starts.hubbard_start(S, "uhf")[2]
    assert e_uhf < e_rhf < 0.0                                   # UHF lowest; Neel energy is 0


def test_gsd_pools_conserve_spin_numbers():
    L, n = 4, 8
    idx = np.arange(2 ** n)
    nup = sum((idx >> i) & 1 for i in range(L))
    ndn = sum((idx >> (L + i)) & 1 for i in range(L))
    g = gsd_pool(L)
    assert len(g) == 162
    for P in g + qeb_pool(g, n):
        M = P.G.to_sparse().tocoo()
        assert np.all(nup[M.row] == nup[M.col]) and np.all(ndn[M.row] == ndn[M.col])


def test_ccsd_start_angles_lower_the_energy():
    """UCCSD pool operators at their CCSD amplitudes approach the exact energy; the opposite signs do not."""
    from dynamic_vite.systems import get_system, geometry
    from dynamic_vite.classical_order import ccsd_init_angles
    S, Hm, _, _, _, ucc = get_system("h4_2.0")
    ang = ccsd_init_angles(S, ucc, geometry("h4_2.0"))
    E = lambda sign: (lambda psi: float(np.vdot(psi, Hm @ psi).real))(
        __import__("functools").reduce(lambda p, L: L.apply(sign * ang[L.name], p), ucc, np.asarray(S.psi0)))
    e_hf = float(np.vdot(S.psi0, Hm @ S.psi0).real)
    assert E(+1) < e_hf and abs(E(+1) - S.E0) < 0.2 * abs(e_hf - S.E0)
    assert E(-1) > e_hf
