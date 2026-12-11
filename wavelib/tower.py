"""A simplified wind turbine tower with three kinds of element.

- Beam elements (two nodes, six degrees of freedom per node) for the tapered steel tower.
- A lumped-mass element at the top, for the nacelle and rotor: a mass and a rotational inertia, without stiffness.
- Spring elements at the foundation, which replace the soil by a lateral and a rotational stiffness.

model() assembles the stiffness and mass of the structure, fixes the vertical motion and the torsion
of the foundation, and returns the first modes. Everything is in SI units.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .cache import disk_cache

H = 80.0                 # height of the tower (m)
D_BASE, D_TOP = 4.2, 2.8  # outer diameters at the base and at the top (m)
WALL = 0.03              # wall thickness (m)
E, G, RHO = 210e9, 80e9, 8500.0   # steel
M_NAC = 1.0e5            # nacelle and rotor mass (kg)
J_NAC = 1.0e6            # their rotational inertia (kg m^2)
L_SOIL = 10.0            # effective embedment length: the rotational spring is k * L_SOIL^2


def _section(z):
    """Area, second moment of area and polar moment of a tube at height z."""
    d_o = D_BASE + (D_TOP - D_BASE) * z / H
    d_i = d_o - 2 * WALL
    A = np.pi * (d_o ** 2 - d_i ** 2) / 4
    I = np.pi * (d_o ** 4 - d_i ** 4) / 64
    return A, I, 2 * I, d_o


def _beam(L, A, I, J):
    """Stiffness and consistent mass (12 x 12) of a beam along the local x axis.

    Local DOFs of each node: (u, v, w, theta_x, theta_y, theta_z); x is the axis of the beam.
    """
    k = np.zeros((12, 12))
    m = np.zeros((12, 12))
    # axial (u) and torsion (theta_x)
    ea = E * A / L
    gj = G * J / L
    for i, j, c in [(0, 0, ea), (6, 6, ea), (0, 6, -ea), (6, 0, -ea),
                    (3, 3, gj), (9, 9, gj), (3, 9, -gj), (9, 3, -gj)]:
        k[i, j] += c
    ma = RHO * A * L / 6
    for i, j, c in [(0, 0, 2), (6, 6, 2), (0, 6, 1), (6, 0, 1)]:
        m[i, j] += ma * c
    # bending in the x-y plane: v and theta_z
    ei = E * I
    kb = ei / L ** 3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                 [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
    mb = RHO * A * L / 420 * np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                                       [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
    vi = [1, 5, 7, 11]
    for a in range(4):
        for b in range(4):
            k[vi[a], vi[b]] += kb[a, b]
            m[vi[a], vi[b]] += mb[a, b]
    # bending in the x-z plane: w and theta_y (the sign of the rotation is reversed)
    S = np.array([1, -1, 1, -1])
    wi = [2, 4, 8, 10]
    for a in range(4):
        for b in range(4):
            k[wi[a], wi[b]] += S[a] * S[b] * kb[a, b]
            m[wi[a], wi[b]] += S[a] * S[b] * mb[a, b]
    return k, m


# local axis x of the beam becomes the global vertical axis z; local y becomes x, local z becomes y
_PERM = [2, 0, 1, 5, 3, 4]


@disk_cache
def model(n=8, ks=1e9, nm=6):
    """First nm modes of the tower with n beam elements and foundation stiffness ks (N/m).

    Returns the frequencies (Hz), the heights and diameters of the nodes (for drawing), and for each mode
    the displacement (x, y) of the nodes, scaled so that its largest value is 1.
    """
    nn = n + 1
    z = np.linspace(0, H, nn)
    K = sp.lil_matrix((6 * nn, 6 * nn))
    M = sp.lil_matrix((6 * nn, 6 * nn))
    diam = np.zeros(nn)
    for e in range(n):
        L = z[e + 1] - z[e]
        A, I, J, _ = _section(0.5 * (z[e] + z[e + 1]))
        ke, me = _beam(L, A, I, J)
        diam[e] = _section(z[e])[3]
        # local DOF index -> global DOF index (the components are permuted, see _PERM)
        g = np.zeros(12, int)
        for node in range(2):
            for i in range(6):
                g[6 * node + i] = 6 * (e + node) + _PERM[i]
        for a in range(12):
            for b in range(12):
                K[g[a], g[b]] += ke[a, b]
                M[g[a], g[b]] += me[a, b]
    diam[n] = _section(H)[3]
    # nacelle and rotor: a lumped mass with rotational inertia at the top node
    top = 6 * n
    for i, c in enumerate([M_NAC, M_NAC, M_NAC, J_NAC, J_NAC, J_NAC]):
        M[top + i, top + i] += c
    # foundation: springs on the lateral and rocking motion of the base; the rotational one is k L^2
    K[0, 0] += ks
    K[1, 1] += ks
    K[3, 3] += ks * L_SOIL ** 2
    K[4, 4] += ks * L_SOIL ** 2
    # the base cannot move vertically or twist
    fixed = {2, 5}
    free = np.array([i for i in range(6 * nn) if i not in fixed])
    Kf = sp.csr_matrix(K)[free][:, free]
    Mf = sp.csr_matrix(M)[free][:, free]
    # two extra modes, in case the lowest ones are rigid-body motions (zero frequency), which are discarded
    lam, vec = spla.eigsh(Kf, k=nm + 2, M=Mf, sigma=0, which="LM")
    order = np.argsort(lam)
    lam, vec = lam[order], vec[:, order]
    freq = np.sqrt(np.abs(lam)) / (2 * np.pi)
    elastic = freq > 1e-2                     # rigid-body modes have (numerically) zero frequency
    lam, vec, freq = lam[elastic][:nm], vec[:, elastic][:, :nm], freq[elastic][:nm]
    modes = []
    for m in range(nm):
        full = np.zeros(6 * nn)
        full[free] = vec[:, m]
        lat = np.c_[full[0::6], full[1::6]]          # lateral displacements (x, y) of the nodes
        rim = full[5::6] * diam / 2                   # tangential displacement of the rim: the twist about z
        both = np.concatenate([lat.ravel(), rim])
        sign = np.sign(both[np.argmax(np.abs(both))])
        scale = np.abs(both).max()                    # the largest displacement is 1
        modes.append(np.c_[lat * sign / scale, rim * sign / scale])
    return {
        "n": n,
        "ks": ks,
        "freq": [float(f) for f in freq],
        "z": [round(float(v), 3) for v in z],
        "diam": [round(float(v), 3) for v in diam],
        "modes": [[[round(float(v), 4) for v in p] for p in mo] for mo in modes],
    }


N_ELEM = 16        # beam elements of the tower (the frequencies change by less than 0.1 % from 16 to 32)
K_SOIL = 1e9       # nominal soil stiffness (N/m)


def all_models():
    """The model of the figure: the nominal mesh and soil stiffness."""
    return [model(n=N_ELEM, ks=K_SOIL)]


@disk_cache
def soil_table(stiffness=(1e7, 1e8, 1e9, 1e10)):
    """The first two sway frequencies (Hz) of the tower for several soil stiffnesses (N/m)."""
    rows = []
    for ks in stiffness:
        r = model(n=N_ELEM, ks=ks, nm=4)
        rows.append((ks, r["freq"][0], r["freq"][2]))
    return rows
