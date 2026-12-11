"""A five-pointed star plate as a finite element model with linear wedge elements.

The outline of the star is triangulated in its plane (Delaunay). Each triangle is then extruded
through the thickness into layers, which gives six-node wedges: the displacement is linear over
the triangle and linear through the thickness. The plate is clamped at its centre, and the
frequencies and mode shapes are computed with the same K and M assembly as before.
Everything is in SI units: a plate of aluminium, 20 cm across and 2 cm thick.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from matplotlib.path import Path
from scipy.spatial import Delaunay, cKDTree

RO, RI, T = 0.10, 0.045, 0.02          # outer and inner radius of the star, and thickness (m)
E, NU, RHO = 70e9, 0.33, 2700.0        # aluminium
NPT = 5                                 # points of the star
CLAMP = 0.02                            # radius of the clamped region at the centre (m)


def outline():
    """Corners of the star, alternating outer and inner, starting from the top point."""
    k = np.arange(2 * NPT)
    ang = k * np.pi / NPT + np.pi / 2
    r = np.where(k % 2 == 0, RO, RI)
    return np.c_[r * np.cos(ang), r * np.sin(ang)]


def _boundary(h):
    V = outline()
    V = np.vstack([V, V[:1]])
    pts = []
    for a, b in zip(V[:-1], V[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
        pts += [a + s * (b - a) for s in np.arange(n) / n]
    return np.array(pts)


def _triangulate(h):
    """Points of the plane mesh (boundary and interior) and the counterclockwise triangles."""
    B = _boundary(h)
    poly = Path(outline())
    g = np.arange(-RO, RO + h / 2, h)
    X, Y = np.meshgrid(g, g)
    G = np.c_[X.ravel(), Y.ravel()]
    G = G[poly.contains_points(G)]
    G = G[cKDTree(B).query(G)[0] > 0.6 * h]           # interior points away from the outline
    P = np.vstack([B, G])
    tri = Delaunay(P).simplices
    tri = tri[poly.contains_points(P[tri].mean(axis=1))]  # drop triangles outside the star
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    D = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    tri[D < 0] = tri[D < 0][:, [0, 2, 1]]
    return P, tri


# three-point rule on a triangle, exact for quadratics: barycentric coordinates, weights A/3
_TRI_L = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
_ZG = np.array([-1, 1]) / np.sqrt(3)  # two-point rule through the thickness, weights 1


def _element(xy, hz, C):
    """Stiffness and consistent mass (18 x 18) of a wedge: triangle xy (3, 2) times a layer of thickness hz.

    Node order: the three nodes of the bottom triangle, then the three of the top triangle; each
    node has the displacement components (u, v, w). The shape functions are
    N_(a,bottom) = L_a(x, y) (1 - zeta)/2 and N_(a,top) = L_a(x, y) (1 + zeta)/2, where L_a are the
    linear functions of the triangle and zeta is the coordinate through the thickness.
    """
    b = np.array([xy[1, 1] - xy[2, 1], xy[2, 1] - xy[0, 1], xy[0, 1] - xy[1, 1]])
    c = np.array([xy[2, 0] - xy[1, 0], xy[0, 0] - xy[2, 0], xy[1, 0] - xy[0, 0]])
    D = (xy[1, 0] - xy[0, 0]) * (xy[2, 1] - xy[0, 1]) - (xy[2, 0] - xy[0, 0]) * (xy[1, 1] - xy[0, 1])
    grad = np.c_[b, c] / D                  # gradient of each L_a in x, y (constant on the triangle)
    A = abs(D) / 2
    Ke = np.zeros((18, 18))
    Me = np.zeros((18, 18))
    for Lq in _TRI_L:
        for zeta in _ZG:
            w = (A / 3) * (hz / 2)
            Nz = np.array([(1 - zeta) / 2, (1 + zeta) / 2])
            dNz = np.array([-1 / hz, 1 / hz])
            N = np.zeros(6)
            dN = np.zeros((6, 3))
            for layer in range(2):
                for a in range(3):
                    n = 3 * layer + a
                    N[n] = Lq[a] * Nz[layer]
                    dN[n] = [grad[a, 0] * Nz[layer], grad[a, 1] * Nz[layer], Lq[a] * dNz[layer]]
            B = np.zeros((6, 18))
            Nm = np.zeros((3, 18))
            for n in range(6):
                cc = 3 * n
                B[0, cc] = dN[n, 0]
                B[1, cc + 1] = dN[n, 1]
                B[2, cc + 2] = dN[n, 2]
                B[3, cc + 1] = dN[n, 2]
                B[3, cc + 2] = dN[n, 1]
                B[4, cc] = dN[n, 2]
                B[4, cc + 2] = dN[n, 0]
                B[5, cc] = dN[n, 1]
                B[5, cc + 1] = dN[n, 0]
                Nm[0, cc] = Nm[1, cc + 1] = Nm[2, cc + 2] = N[n]
            Ke += w * B.T @ C @ B
            Me += w * RHO * Nm.T @ Nm
    return Ke, Me


def _elasticity():
    lam = E * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E / (2 * (1 + NU))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] = lam + 2 * mu
    C[3, 3] = C[4, 4] = C[5, 5] = mu
    return C


def all_models(densities=(1, 2, 3, 4)):
    """The models for the mesh densities of the interactive figure."""
    return [model(density=d) for d in densities]


def model(density=1, nm=6):
    """First nm modes of the star plate, clamped at its centre, for a mesh of the given density.

    The spacing of the plane mesh is RO / (6 density) and there are 2 density layers through the thickness.
    Returns the frequencies (Hz), the surface faces (triangles and quadrilaterals), the coordinates of the
    surface nodes (m) and, for each mode, the displacement of those nodes scaled so that the largest
    component is 1.
    """
    h = RO / (6 * density)
    nz = 2 * density
    hz = T / nz
    P, tri = _triangulate(h)
    n2 = len(P)
    levels = nz + 1
    coords = np.array([[P[i, 0], P[i, 1], k * hz] for k in range(levels) for i in range(n2)])
    cells = []
    for k in range(nz):
        for t in tri:
            cells.append([k * n2 + t[0], k * n2 + t[1], k * n2 + t[2],
                          (k + 1) * n2 + t[0], (k + 1) * n2 + t[1], (k + 1) * n2 + t[2]])
    cells = np.array(cells)
    C = _elasticity()
    rows, cols, kv, mv = [], [], [], []
    for cell in cells:
        Ke, Me = _element(coords[cell[:3], :2], hz, C)
        dofs = (3 * cell[:, None] + np.arange(3)).ravel()
        rows.append(np.repeat(dofs, 18))
        cols.append(np.tile(dofs, 18))
        kv.append(Ke.ravel())
        mv.append(Me.ravel())
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    nn = len(coords)
    K = sp.coo_matrix((np.concatenate(kv), (rows, cols)), shape=(3 * nn, 3 * nn)).tocsr()
    M = sp.coo_matrix((np.concatenate(mv), (rows, cols)), shape=(3 * nn, 3 * nn)).tocsr()
    clamped = np.hypot(coords[:, 0], coords[:, 1]) < CLAMP
    free = np.where(np.repeat(~clamped, 3))[0]
    Kf, Mf = K[free][:, free], M[free][:, free]
    lam, vec = spla.eigsh(Kf, k=nm, M=Mf, sigma=0, which="LM")
    order = np.argsort(lam)
    lam, vec = lam[order], vec[:, order]
    freq = np.sqrt(lam) / (2 * np.pi)
    modes = []
    for m in range(nm):
        full = np.zeros(3 * nn)
        full[free] = vec[:, m]
        u = full.reshape(-1, 3)
        big = u.flat[np.argmax(np.abs(u))]
        modes.append(u / big)
    # faces of the wedges used by one element only are on the surface
    faces_of = [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
    count = {}
    for cell in cells:
        for f in faces_of:
            key = tuple(sorted(cell[list(f)]))
            count[key] = count.get(key, 0) + 1
    faces = []
    for cell in cells:
        for f in faces_of:
            q = cell[list(f)]
            if count[tuple(sorted(q))] == 1:
                faces.append([int(v) for v in q])
    surf = sorted({v for f in faces for v in f})
    new = {v: i for i, v in enumerate(surf)}
    return {
        "density": density,
        "elements": int(len(cells)),
        "freq": [float(f) for f in freq],
        "nodes": [[round(float(v), 5) for v in coords[v]] for v in surf],
        "faces": [[new[v] for v in f] for f in faces],
        "modes": [[[round(float(v), 4) for v in modes[m][v]] for v in surf] for m in range(nm)],
    }
