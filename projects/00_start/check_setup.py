# %% [markdown]
# # First file: check that everything works
#
# Each block between two lines that start with "# %%" is a cell.
# Click "Run Cell" above a cell, or put the cursor inside and press Shift+Enter.

# %% Cell 1: which Python is running, and are the libraries there?
import sys
import importlib.metadata as meta

print("Python", sys.version.split()[0], "at", sys.executable)
names = ["numpy", "scipy", "matplotlib", "pandas", "scikit-learn", "scikit-fem",
         "ngsolve", "smac", "rcwa", "h5py", "gmsh", "pyvista"]
missing = []
for name in names:
    try:
        print(f"  {name:14s}{meta.version(name)}")
    except meta.PackageNotFoundError:
        missing.append(name)
print("Everything is installed." if not missing else f"MISSING: {missing}")

# %% Cell 2: a first figure, a 5 Hz wave with noise and its spectrum
import numpy as np
import matplotlib.pyplot as plt

fs = 200                                   # samples per second
t = np.arange(0, 4, 1 / fs)                # 4 seconds of time
rng = np.random.default_rng(0)
x = np.sin(2 * np.pi * 5 * t) + 0.8 * rng.standard_normal(t.size)

f = np.fft.rfftfreq(t.size, 1 / fs)
X = 2 * np.abs(np.fft.rfft(x)) / t.size

fig, ax = plt.subplots(2, 1, figsize=(7, 4), layout="constrained")
ax[0].plot(t, x, lw=0.8)
ax[0].set(xlabel="time (s)", ylabel="signal")
ax[1].plot(f, X)
ax[1].set(xlabel="frequency (Hz)", ylabel="amplitude", xlim=(0, 30))
from pathlib import Path
folder = Path("projects/00_start")
if not folder.exists():                    # started from inside that folder
    folder = Path(".")
fig.savefig(folder / "first_figure.png", dpi=150)
plt.show()
print("Largest peak at", f[X.argmax()], "Hz")

# %% Cell 3: try it yourself
# Change the 5 in cell 2 to 12, run cell 2 again, and look at the peak.
