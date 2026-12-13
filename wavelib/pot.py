"""A hollow, tapered, square flowerpot as a finite element model with 8-node hexahedra.

model() builds the mesh (a structured grid of hexahedral cells, with the wall and the base
kept and the inside removed), assembles the stiffness K and mass M of 3D linear elasticity
with 2x2x2 Gauss points, fixes the nodes of the base, and returns the first vibration modes
for the interactive figure. Everything is in SI units: a terracotta pot, 20 cm high.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .cache import disk_cache

# geometry in metres: base width, top width, height
WB, WT, H = 0.20, 0.28, 0.20
# material: terracotta
E, NU, RHO = 20e9, 0.2, 2000.0

# local corners of a hexahedron in natural coordinates (xi, eta, zeta) = (+-1, +-1, +-1)
_SIGN = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
_CORNER = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
# faces of a hexahedron, as corner indices
_FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
_G = 1 / np.sqrt(3)
_GAUSS = np.array([[a, b, c] for a in (-_G, _G) for b in (-_G, _G) for c in (-_G, _G)])


def _shape(xi):
    """Trilinear shape functions N (8,) and their derivatives with respect to xi, eta, zeta (8, 3)."""
    s = _SIGN
    fx, fy, fz = 1 + s[:, 0] * xi[0], 1 + s[:, 1] * xi[1], 1 + s[:, 2] * xi[2]
    N = fx * fy * fz / 8
    dN = np.empty((8, 3))
    dN[:, 0] = s[:, 0] * fy * fz / 8
    dN[:, 1] = fx * s[:, 1] * fz / 8
    dN[:, 2] = fx * fy * s[:, 2] / 8
    return N, dN


def _elasticity(E, nu):
    """Matrix D with stress = D strain, in the order (xx, yy, zz, yz, xz, xy) with engineering shears."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] = lam + 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def _element(X, D):
    """Stiffness and consistent mass of one hexahedron with corner coordinates X (8, 3)."""
    Ke = np.zeros((24, 24))
    Me = np.zeros((24, 24))
    for xi in _GAUSS:
        N, dN = _shape(xi)
        A = X.T @ dN                      # A[q, p] = dx_q / dxi_p
        detA = np.linalg.det(A)
        dNx = dN @ np.linalg.inv(A)       # dNx[a, q] = dN_a / dx_q
        B = np.zeros((6, 24))
        for a in range(8):
            c = 3 * a
            B[0, c] = dNx[a, 0]
            B[1, c + 1] = dNx[a, 1]
            B[2, c + 2] = dNx[a, 2]
            B[3, c + 1] = dNx[a, 2]
            B[3, c + 2] = dNx[a, 1]
            B[4, c] = dNx[a, 2]
            B[4, c + 2] = dNx[a, 0]
            B[5, c] = dNx[a, 1]
            B[5, c + 1] = dNx[a, 0]
        Ke += detA * B.T @ D @ B
        Nm = np.zeros((3, 24))
        for a in range(8):
            Nm[0, 3 * a] = Nm[1, 3 * a + 1] = Nm[2, 3 * a + 2] = N[a]
        Me += detA * RHO * Nm.T @ Nm
    return Ke, Me


def _mesh(nx, nz, nw, nb):
    """Hexahedral cells of the pot: a nx x nx x nz grid of cells, keeping the walls and the base.

    Nodes sit on a grid (i, j, k); the horizontal extent of level k tapers linearly from the base to the top.
    Returns the node coordinates, the list of cells (8 global node indices each), and the level of each node.
    """
    cells_idx = []
    for i in range(nx):
        for j in range(nx):
            for k in range(nz):
                if k < nb or i < nw or i >= nx - nw or j < nw or j >= nx - nw:
                    cells_idx.append((i, j, k))
    node_id = {}
    coords = []
    level = []

    def node(i, j, k):
        key = (i, j, k)
        if key not in node_id:
            node_id[key] = len(coords)
            half = (WB + (WT - WB) * k / nz) / 2
            coords.append([-half + 2 * half * i / nx, -half + 2 * half * j / nx, H * k / nz])
            level.append(k)
        return node_id[key]

    cells = []
    for (i, j, k) in cells_idx:
        cells.append([node(i + c[0], j + c[1], k + c[2]) for c in _CORNER])
    return np.array(coords), np.array(cells), np.array(level)


def _assemble(coords, cells, D):
    n = len(coords)
    rows, cols, kv, mv = [], [], [], []
    for cell in cells:
        Ke, Me = _element(coords[cell], D)
        dofs = (3 * cell[:, None] + np.arange(3)).ravel()
        rows.append(np.repeat(dofs, 24))
        cols.append(np.tile(dofs, 24))
        kv.append(Ke.ravel())
        mv.append(Me.ravel())
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    K = sp.coo_matrix((np.concatenate(kv), (rows, cols)), shape=(3 * n, 3 * n)).tocsr()
    M = sp.coo_matrix((np.concatenate(mv), (rows, cols)), shape=(3 * n, 3 * n)).tocsr()
    return K, M


@disk_cache
def model(nx=24, nz=18, nw=3, nb=3, nm=6):
    """First nm modes of the flowerpot with its base fixed.

    Returns the frequencies (Hz), the surface faces of the mesh (for drawing), the coordinates (m)
    of the nodes on the surface, and for each mode the displacement of those nodes, scaled so
    that its largest component is 1. The walls are nw cells thick and the base nb cells thick,
    so the thickness is about 2.5 cm for the default mesh.
    """
    coords, cells, level = _mesh(nx, nz, nw, nb)
    D = _elasticity(E, NU)
    K, M = _assemble(coords, cells, D)
    free = np.where(np.repeat(level > 0, 3))[0]          # the base nodes (level 0) are fixed
    Kf, Mf = K[free][:, free], M[free][:, free]
    lam, vec = spla.eigsh(Kf, k=nm, M=Mf, sigma=0, which="LM")
    order = np.argsort(lam)
    lam, vec = lam[order], vec[:, order]
    freq = np.sqrt(lam) / (2 * np.pi)
    modes = []
    for m in range(nm):
        full = np.zeros(3 * len(coords))
        full[free] = vec[:, m]
        u = full.reshape(-1, 3)
        big = u.flat[np.argmax(np.abs(u))]          # largest component, with its sign
        modes.append(u / big)                        # now that component is exactly 1
    # faces used by one cell only are on the surface
    count = {}
    for cell in cells:
        for f in _FACES:
            key = tuple(sorted(cell[list(f)]))
            count[key] = count.get(key, 0) + 1
    quads = []
    for cell in cells:
        for f in _FACES:
            q = cell[list(f)]
            if count[tuple(sorted(q))] == 1:
                quads.append([int(v) for v in q])
    # keep only the nodes on the surface, renumbered
    surf = sorted({v for q in quads for v in q})
    new = {v: i for i, v in enumerate(surf)}
    return {
        "elements": int(len(cells)),
        "freq": [float(f) for f in freq],
        "nodes": [[round(float(v), 5) for v in coords[v]] for v in surf],
        "quads": [[new[v] for v in q] for q in quads],
        "modes": [[[round(float(v), 4) for v in modes[m][v]] for v in surf] for m in range(nm)],
    }


@disk_cache
def convergence(sizes=(8, 16, 24, 32, 40), nm=4):
    """Mesh convergence of the flowerpot: its first frequencies for several meshes.

    The meshes keep the thickness of the walls and of the base at about 2.5 cm: the number of cells
    across is nx, the walls and the base are nx / 8 cells thick, and there are 3 nx / 4 cells up.
    Returns the number of elements and the frequencies (Hz) of each mesh; the largest size is the
    finest mesh, which is used as the reference in the convergence test.
    """
    out = []
    for nx in sizes:
        r = model(nx=nx, nz=3 * nx // 4, nw=nx // 8, nb=nx // 8, nm=nm)
        out.append((r["elements"], r["freq"]))
    return out
