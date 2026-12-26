# %% [markdown]
# # First finite-element computation with NGSolve
# Resonances of the air in a closed, rigid cylinder, compared with the exact values.
# Five steps that return in every FEM project: geometry, mesh, space, matrices, solve.

# %% Cell 1: geometry and mesh
import numpy as np
from scipy.special import jnp_zeros
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from ngsolve import Mesh, H1, BilinearForm, GridFunction, grad, dx
from netgen.occ import Cylinder, OCCGeometry, Z

R, H, c = 0.038, 0.255, 343.0              # radius, height (m), speed of sound (m/s)
mesh = Mesh(OCCGeometry(Cylinder((0, 0, 0), Z, r=R, h=H)).GenerateMesh(maxh=0.03))
mesh.Curve(3)                              # curved elements for the round wall
print("elements:", mesh.ne)

# %% Cell 2: the space of functions (polynomials of degree 3 on every element)
fes = H1(mesh, order=3)
p, q = fes.TnT()                           # trial and test function
print("unknowns:", fes.ndof)

# %% Cell 3: the matrices of  K p = k^2 M p.  Rigid walls need no extra condition.
K = BilinearForm(grad(p) * grad(q) * dx).Assemble()
M = BilinearForm(p * q * dx).Assemble()


def to_scipy(a):
    val, col, ptr = a.mat.CSR()
    return csr_matrix((np.array(val), np.array(col), np.array(ptr)), shape=(a.mat.height, a.mat.width))


# %% Cell 4: solve and compare
k2, modes = eigsh(to_scipy(K), 7, to_scipy(M), sigma=100.0)
order = np.argsort(k2)
f = np.sqrt(np.maximum(k2[order], 0)) * c / (2 * np.pi)

# exact: n half-waves along the axis; radial part from the zeros of J1' (counted twice) and J0'
radial = [0.0] + 2 * [jnp_zeros(1, 1)[0]] + 2 * [jnp_zeros(2, 1)[0]] + [jnp_zeros(0, 1)[0]]
exact = np.sort([c / 2 * np.hypot(n / H, z / (np.pi * R)) for n in range(8) for z in radial])[:7]
print(" computed (Hz)   exact (Hz)")
for a, b in zip(f, exact):
    print(f"{a:12.2f} {b:12.2f}")

# %% Cell 5: look at a mode (a picture file that works everywhere)
from pathlib import Path
import pyvista as pv
from ngsolve import VTKOutput

folder = Path("projects/00_start") if Path("projects/00_start").exists() else Path(".")
g = GridFunction(fes)
g.vec.FV().NumPy()[:] = modes[:, order[2]]
VTKOutput(mesh, coefs=[g], names=["pressure"], filename=str(folder / "mode"), subdivision=2).Do()
grid = pv.read(folder / "mode.vtu")
plot = pv.Plotter(off_screen=True, window_size=(500, 700))
plot.add_mesh(grid, scalars="pressure", cmap="BrBG", show_scalar_bar=False)
plot.view_vector((1, -1, 0.35))
plot.screenshot(folder / "mode.png")
print("picture saved:", folder / "mode.png")

# %% Cell 6: the same, interactive (run this one in the Interactive window)
# from ngsolve.webgui import Draw
# Draw(g)
