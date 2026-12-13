"""A five-pointed star plate as a shell model: flat four-node shell elements.

Each element is a bilinear quadrilateral with three kinds of behaviour:
- a membrane (stretching in its plane, displacements u and v), with 2x2 Gauss points;
- bending of the midsurface (rotations psi_x and psi_y of the normal), with 2x2 Gauss points;
- transverse shear (Reissner-Mindlin), with the MITC4 assumed-strain interpolation, which avoids
  shear locking in thin plates.
The star is meshed with five kites, one per point of the star, each a structured grid of quadrilaterals.
The plate is clamped at its centre. Everything is in SI units: an aluminium plate, 2 cm thick.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .cache import disk_cache

RO, RI, T = 0.10, 0.045, 0.02            # outer and inner radius of the star, thickness (m)
E, NU, RHO = 70e9, 0.33, 2700.0          # aluminium
NPT = 5                                   # points of the star
CLAMP = 0.02                              # radius of the clamped region at the centre (m)
KAPPA = 5.0 / 6.0                         # shear correction factor of the Reissner-Mindlin plate
G = E / (2 * (1 + NU))

_GP = np.array([-1, 1]) / np.sqrt(3)      # 2x2 Gauss points (weights 1)
_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)  # natural coordinates of the corners
_TIE_A, _TIE_C = (0.0, -1.0), (0.0, 1.0)  # tying points for the covariant shear gamma_xi
_TIE_D, _TIE_B = (-1.0, 0.0), (1.0, 0.0)  # tying points for the covariant shear gamma_eta


def _N(xi, eta):
    """Bilinear shape functions and their derivatives with respect to xi and eta."""
    s, t = _CORNERS[:, 0], _CORNERS[:, 1]
    N = 0.25 * (1 + s * xi) * (1 + t * eta)
    dxi = 0.25 * s * (1 + t * eta)
    deta = 0.25 * t * (1 + s * xi)
    return N, dxi, deta


def _jacobian(xy, xi, eta):
    """J[i, j] = d x_j / d (xi, eta)_i, the matrix relating natural and physical derivatives."""
    _, dxi, deta = _N(xi, eta)
    return np.array([dxi @ xy, deta @ xy])


def _physical(xy, xi, eta):
    """Shape functions, their physical derivatives, the Jacobian matrix and its determinant at a point."""
    N, dxi, deta = _N(xi, eta)
    J = _jacobian(xy, xi, eta)
    Ji = np.linalg.inv(J)
    dx, dy = Ji @ np.array([dxi, deta])
    return N, dx, dy, J, Ji, np.linalg.det(J)


def _shear_rows(xy, xi, eta):
    """Rows of the physical shears (gamma_xz, gamma_yz) at a point, in the DOFs (w, psi_x, psi_y) of the four nodes.

    Returns two arrays of shape (12,): the rows for gamma_xz and gamma_yz.
    """
    N, dx, dy, J, Ji, _ = _physical(xy, xi, eta)
    rx = np.zeros(12)
    ry = np.zeros(12)
    for i in range(4):
        rx[3 * i], rx[3 * i + 1] = dx[i], N[i]       # gamma_xz = w_x + psi_x
        ry[3 * i], ry[3 * i + 2] = dy[i], N[i]       # gamma_yz = w_y + psi_y
    return rx, ry, J


def _mitc_shear(xy, xi, eta):
    """Assumed (MITC4) rows of the shears at a Gauss point: the covariant shears are tied to the edge midpoints."""
    # covariant shear gamma_xi = x_xi * gamma_xz + y_xi * gamma_yz, at a point
    def cov(p):
        rx, ry, J = _shear_rows(xy, *p)
        return J[0, 0] * rx + J[0, 1] * ry, J[1, 0] * rx + J[1, 1] * ry
    g_xi_A, _ = cov(_TIE_A)
    g_xi_C, _ = cov(_TIE_C)
    _, g_eta_D = cov(_TIE_D)
    _, g_eta_B = cov(_TIE_B)
    gxi = 0.5 * (1 - eta) * g_xi_A + 0.5 * (1 + eta) * g_xi_C
    geta = 0.5 * (1 - xi) * g_eta_D + 0.5 * (1 + xi) * g_eta_B
    _, _, _, _, Ji, _ = _physical(xy, xi, eta)
    rx = Ji[0, 0] * gxi + Ji[0, 1] * geta
    ry = Ji[1, 0] * gxi + Ji[1, 1] * geta
    return rx, ry


def _plate_D(thick):
    """Membrane, bending and shear constitutive matrices of an isotropic plate."""
    c = E / (1 - NU ** 2)
    Dp = np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    Dm = c * thick * Dp
    Db = c * thick ** 3 / 12 * Dp
    Ds = KAPPA * G * thick
    return Dm, Db, Ds


def _element(xy, thick):
    """Stiffness (20 x 20) and consistent mass (20 x 20) of a shell element.

    Node order: the four corners; each node carries (u, v, w, psi_x, psi_y).
    """
    Dm, Db, Ds = _plate_D(thick)
    K = np.zeros((20, 20))
    M = np.zeros((20, 20))
    for xi in _GP:
        for eta in _GP:
            N, dx, dy, J, Ji, detJ = _physical(xy, xi, eta)
            # membrane: u_x, v_y, u_y + v_x
            Bm = np.zeros((3, 20))
            # bending: psi_x,x ; psi_y,y ; psi_x,y + psi_y,x
            Bb = np.zeros((3, 20))
            for i in range(4):
                Bm[0, 5 * i] = dx[i]
                Bm[1, 5 * i + 1] = dy[i]
                Bm[2, 5 * i] = dy[i]
                Bm[2, 5 * i + 1] = dx[i]
                Bb[0, 5 * i + 3] = dx[i]
                Bb[1, 5 * i + 4] = dy[i]
                Bb[2, 5 * i + 3] = dy[i]
                Bb[2, 5 * i + 4] = dx[i]
            w = detJ
            K += w * Bm.T @ Dm @ Bm
            K += w * Bb.T @ Db @ Bb
            # shear, with the assumed (MITC4) interpolation
            rx, ry = _mitc_shear(xy, xi, eta)
            Bs = np.zeros((2, 20))
            for i in range(4):
                Bs[0, 5 * i + 2] = rx[3 * i]
                Bs[0, 5 * i + 3] = rx[3 * i + 1]
                Bs[1, 5 * i + 2] = ry[3 * i]
                Bs[1, 5 * i + 4] = ry[3 * i + 2]
            K += w * Bs.T @ (Ds * np.eye(2)) @ Bs
            # mass: translations with rho t, rotations with rho t^3 / 12
            Nm = np.zeros((5, 20))
            for i in range(4):
                for c in range(3):
                    Nm[c, 5 * i + c] = N[i]
                for c in (3, 4):
                    Nm[c, 5 * i + c] = N[i]
            Mdiag = np.array([RHO * thick] * 3 + [RHO * thick ** 3 / 12] * 2)
            M += w * Nm.T @ np.diag(Mdiag) @ Nm
    return K, M


def _mesh(n):
    """Five kites, one per point of the star, each a grid of n x n bilinear quadrilaterals.

    Returns the node coordinates (N, 2) and the elements (quadrilaterals, counterclockwise).
    """
    pts = {}
    coords = []

    def node(p):
        key = (round(p[0], 9), round(p[1], 9))
        if key not in pts:
            pts[key] = len(coords)
            coords.append([p[0], p[1]])
        return pts[key]

    elems = []
    for k in range(NPT):
        th = np.pi / 2 + 2 * np.pi * k / NPT
        C = np.array([0.0, 0.0])
        O = RO * np.array([np.cos(th), np.sin(th)])
        I1 = RI * np.array([np.cos(th - np.pi / NPT), np.sin(th - np.pi / NPT)])
        I2 = RI * np.array([np.cos(th + np.pi / NPT), np.sin(th + np.pi / NPT)])
        corners = np.array([C, I1, O, I2])          # matches _CORNERS: (-1,-1), (1,-1), (1,1), (-1,1)
        g = np.linspace(-1, 1, n + 1)
        ids = np.zeros((n + 1, n + 1), int)
        for a, xi in enumerate(g):
            for b, eta in enumerate(g):
                N, _, _ = _N(xi, eta)
                ids[a, b] = node(N @ corners)
        for a in range(n):
            for b in range(n):
                elems.append([ids[a, b], ids[a + 1, b], ids[a + 1, b + 1], ids[a, b + 1]])
    return np.array(coords), np.array(elems)


@disk_cache
def model(n=8, nm=6):
    """First nm modes of the star plate, clamped at its centre, with n x n elements per kite.

    Returns the frequencies (Hz), the surface faces (for drawing: top and bottom faces and the sides,
    as indices into the list of top nodes followed by the bottom nodes), the coordinates of the
    mid-surface nodes (m) and, for each mode, the displacement (u, v, w) of the nodes, scaled so that
    the largest component is 1.
    """
    X, quads = _mesh(n)
    nn = len(X)
    ne = len(quads)
    K = sp.lil_matrix((5 * nn, 5 * nn))
    M = sp.lil_matrix((5 * nn, 5 * nn))
    for q in quads:
        xy = X[q]
        ke, me = _element(xy, T)
        g = np.array([5 * v + c for v in q for c in range(5)])
        for a in range(20):
            for b in range(20):
                K[g[a], g[b]] += ke[a, b]
                M[g[a], g[b]] += me[a, b]
    clamped = np.hypot(X[:, 0], X[:, 1]) < CLAMP
    free = np.where(np.repeat(~clamped, 5))[0]
    Kf = sp.csr_matrix(K)[free][:, free]
    Mf = sp.csr_matrix(M)[free][:, free]
    lam, vec = spla.eigsh(Kf, k=nm, M=Mf, sigma=0, which="LM")
    order = np.argsort(lam)
    lam, vec = lam[order], vec[:, order]
    freq = np.sqrt(lam) / (2 * np.pi)
    modes = []
    for m in range(nm):
        full = np.zeros(5 * nn)
        full[free] = vec[:, m]
        disp = full.reshape(-1, 5)[:, :3]           # u, v, w
        big = disp.flat[np.argmax(np.abs(disp))]
        modes.append(disp / big)
    # faces: top, bottom, and the sides along the boundary edges
    faces = [list(map(int, q)) for q in quads]
    faces += [[int(v) + nn for v in q] for q in quads]
    edges = {}
    for q in quads:
        for a in range(4):
            e = tuple(sorted((q[a], q[(a + 1) % 4])))
            edges[e] = edges.get(e, 0) + 1
    for (a, b), c in edges.items():
        if c == 1:
            faces.append([int(a), int(b), int(b) + nn, int(a) + nn])
    return {
        "n": n,
        "elements": int(ne),
        "freq": [float(f) for f in freq],
        "nodes": [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in X],
        "faces": faces,
        "modes": [[[round(float(v), 4) for v in p] for p in mo] for mo in modes],
    }


def all_models(ns=(4, 8, 12, 16)):
    """The models for the interactive figure, one per mesh."""
    return [model(n=n) for n in ns]
