# %% [markdown]
# # Feasibility tests: can NGSolve replace COMSOL in this portfolio?
# These are rough tests, not the models of the entries. They contain part of the
# solution of Entry 3: if you want to find it yourself, do not read them yet.

# %% Cell 1: helpers
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs, eigsh
from ngsolve import (Mesh, H1, VectorH1, Periodic, BilinearForm, TaskManager, InnerProduct,
                     Grad, Trace, grad, dx, ds)
from netgen.occ import (Cylinder, Rectangle, Glue, OCCGeometry, IdentificationType, X, Y, Z)


def to_scipy(form):
    val, col, ptr = form.mat.CSR()
    return csr_matrix((np.array(val), np.array(col), np.array(ptr)),
                      shape=(form.mat.height, form.mat.width))


def reduced(form, free):
    return to_scipy(form)[free][:, free].tocsc()


# %% Cell 2: steel disc closing an air-filled cylinder (material data as quoted in the plan)
R, H, h, c, rho0 = 0.038, 0.255, 0.38e-3, 343.0, 1.2
E, nu, rhos = 210e9, 0.3, 7800.0


def coupled(degree=3, size_disc=0.006, size_air=0.02):
    air = Cylinder((0, 0, 0), Z, r=R, h=H); air.mat("air")
    disc = Cylinder((0, 0, H), Z, r=R, h=h); disc.mat("steel"); disc.maxh = size_disc
    for f in disc.faces:
        if abs(f.center.z - (H + h / 2)) < h / 4:
            f.name = "rim"
    body = Glue([air, disc])
    for f in body.faces:
        if abs(f.center.z - H) < 1e-7:
            f.name = "wet"
    mesh = Mesh(OCCGeometry(body).GenerateMesh(maxh=size_air)); mesh.Curve(degree)
    fes = VectorH1(mesh, order=degree, definedon="steel", dirichlet="rim") * H1(mesh, order=3, definedon="air")
    (u, p), (v, q) = fes.TnT()
    eps = lambda w: 0.5 * (Grad(w) + Grad(w).trans)
    lam, mu = E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu)
    s = 1e5                                        # scaling of the pressure unknown
    K, M = BilinearForm(fes), BilinearForm(fes)
    K += (2 * mu * InnerProduct(eps(u), eps(v)) + lam * Trace(eps(u)) * Trace(eps(v))) * dx("steel")
    K += -s * p * v[2] * ds("wet") + grad(p) * grad(q) * dx("air")
    M += rhos * u * v * dx("steel") + p * q / c**2 * dx("air") + rho0 / s * u[2] * q * ds("wet")
    with TaskManager():
        K.Assemble(); M.Assemble()
    fd = fes.FreeDofs()
    free = np.array([i for i in range(len(fd)) if fd[i]])
    w2 = eigs(reduced(K, free), 24, reduced(M, free), sigma=(2 * np.pi * 1500) ** 2, return_eigenvectors=False)
    f = np.sort(np.sqrt(np.abs(w2.real))) / 2 / np.pi
    return f[(f > 50) & (f < 3000)], len(free)


f, n = coupled()
print(f"coupled, degree 3, {n} unknowns (Hz):", np.round(f, 1))
print("semi-analytical (quoted)   636.9 707.7 1347 1394 2018 2289 2607 2645 2697 2730 2968")
print("The bending modes that are not axisymmetric appear twice in the computation.")
# coupled(degree=4, size_disc=0.005) gives 637.8, 708.2, ... and takes about two minutes

# %% Cell 3: Bloch waves in an empty square lattice; exact eigenvalues |q + G|^2
cell = Rectangle(1, 1).Face()
cell.edges.Max(X).Identify(cell.edges.Min(X), "x", IdentificationType.PERIODIC)
cell.edges.Max(Y).Identify(cell.edges.Min(Y), "y", IdentificationType.PERIODIC)
mesh = Mesh(OCCGeometry(cell, dim=2).GenerateMesh(maxh=0.15))
q = np.array([1.1, 0.4])
fes = Periodic(H1(mesh, order=4, complex=True), phase=[complex(np.exp(1j * q[0])), complex(np.exp(1j * q[1]))])
u, v = fes.TnT()
K = BilinearForm(grad(u) * grad(v) * dx).Assemble()
M = BilinearForm(u * v * dx).Assemble()
A, B = to_scipy(K), to_scipy(M)
free = np.flatnonzero(np.abs(B.diagonal()) > 1e-14)     # the copies on the other side are unused
A, B = A[free][:, free].tocsc(), B[free][:, free].tocsc()
print("Hermitian up to", abs(A - A.conj().T).max())
bands = np.sort(eigsh(A, 6, B, sigma=0.3, return_eigenvectors=False))
G = 2 * np.pi * np.array([[i, j] for i in range(-3, 4) for j in range(-3, 4)])
exact = np.sort(((q + G) ** 2).sum(1))[:6]
print("bands ", np.round(bands, 4)); print("exact ", np.round(exact, 4))
