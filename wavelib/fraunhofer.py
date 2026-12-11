"""Vibration of a rotating shaft with unbalance (Fraunhofer IIS/EAS dataset, version 1).

A shaft driven by a DC motor passes through a roller bearing; unbalance masses of
two sizes at three radii were attached to it. Vibration is sampled at 4096 Hz.
Development files (D) cover 630 to 2330 rpm; evaluation files (E) cover 1060 to 1900 rpm.

The archive (about 2.6 GB) is not in the repository. data/fraunhofer/fraunhofer_blocks.npz
holds one block of 1 second per minute of each file (channel Vibration_1 and the measured
speed of the block), made from the CSV files. It is git-ignored.
"""
import numpy as np
from scipy import signal

FS = 4096
ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "fraunhofer"
# unbalance strength: 0 none; 1 to 4 by mass x radius (g x mm)
STRENGTH = {"0": 0.0, "1": 3.281 * 14, "2": 3.281 * 18.5, "3": 3.281 * 23, "4": 6.614 * 23}
CLASSES = ["none", "1", "2", "3", "4"]


def blocks():
    """Dictionary: file name ('0D', ..., '4E') -> (blocks of 4096 samples, measured rpm per block)."""
    d = np.load(ROOT / "fraunhofer_blocks.npz")
    names = ["0D", "1D", "2D", "3D", "4D", "0E", "1E", "2E", "3E", "4E"]
    return {n: (d[n + "_x"], d[n + "_rpm"]) for n in names}


def spectrum(x):
    f = np.fft.rfftfreq(x.size, 1 / FS)
    w = signal.windows.hann(x.size, sym=False)
    return f, 2 * np.abs(np.fft.rfft((x - x.mean()) * w)) / w.sum()


def local_snr(f, A, q, skip=20.0, half=150.0):
    """Log10 of the peak at q against the median of the spectrum 20 to 150 Hz away from q."""
    df = f[1] - f[0]
    tol = max(1.5 * df, 0.02 * q)
    near = np.abs(f - q)
    pk = A[near <= tol].max()
    loc = (near <= half) & (near > skip)
    return np.log10(pk / (np.median(A[loc]) + 1e-12) + 1e-3)


def rule_score(x, rpm):
    """Line score at the rotation frequency (the first multiple of the measured shaft frequency)."""
    f, A = spectrum(x)
    return float(local_snr(f, A, rpm / 60.0))


def scores(names):
    """Scores, classes and split of every block of the given files."""
    data = blocks()
    S, C, Sp = [], [], []
    for n in names:
        X, R = data[n]
        for x, r in zip(X, R):
            S.append(rule_score(x, r)); C.append(n[0]); Sp.append(n[1])
    return np.array(S), np.array(C), np.array(Sp)


def balanced_presence(S, C, thr):
    """Balanced accuracy of 'unbalance present' (strengths 1 to 4 together) against 'none'."""
    pred = S > thr
    present = C != "0"
    return 0.5 * (pred[present].mean() + (~pred[~present]).mean())


def tune_threshold(S, C):
    grid = np.linspace(np.percentile(S, 1), np.percentile(S, 99), 400)
    return float(max(grid, key=lambda t: balanced_presence(S, C, t)))


def sample_spectra(block=3):
    """Spectrum of one block of each of four conditions (no unbalance, 1, 3 and 4), at about
    1200 rpm, with a triangle at the rotation frequency."""
    import matplotlib.pyplot as plt
    from wavelib.style import DEEP, TEAL, WARM, GREY
    data = blocks()
    picks = [("0E", "no unbalance"), ("1E", "strength 1"), ("3E", "strength 3"), ("4E", "strength 4")]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), layout="constrained")
    ymax = 0.0
    spectra = []
    for name, label in picks:
        x, rpm = data[name][0][block], data[name][1][block]
        f, A = spectrum(x)
        spectra.append((f, A, rpm, label))
        ymax = max(ymax, A[(f > 2) & (f <= 300)].max())
    for ax, (f, A, rpm, label) in zip(axes.ravel(), spectra):
        m = (f > 2) & (f <= 300)
        ax.plot(f[m], A[m], lw=.9, color=DEEP)
        ax.fill_between(f[m], 0, A[m], color=TEAL, alpha=.3, lw=0)
        fr = rpm / 60.0
        ax.plot([fr], [ymax * 1.08], "v", color=WARM, ms=6, ls="none")
        ax.set(xlim=(0, 300), ylim=(0, ymax * 1.2), xlabel="frequency (Hz)", ylabel="amplitude",
               title=f"{label}, {rpm:.0f} rpm ({fr:.2f} Hz)")
    return fig


# ---- the rule with parameters, as optimised by SMAC3 on the development recordings ----------
def spectra_of(names):
    """Spectra (one row per block), rotation frequencies and classes of the given files."""
    data = blocks()
    A, R, C = [], [], []
    for n in names:
        X, RP = data[n]
        for x, r in zip(X, RP):
            A.append(spectrum(x)[1]); R.append(r / 60.0); C.append(n[0])
    return np.array(A), np.array(R), np.array(C)


def line_scores(A, fr, p):
    """Score S of the rotation-frequency line of every block, for parameters p."""
    f = np.fft.rfftfreq(FS, 1 / FS)
    df = f[1] - f[0]
    out = np.empty(A.shape[0])
    for i in range(A.shape[0]):
        q = fr[i]
        tol = max(p["tol_bins"] * df, p["tol_frac"] * q)
        near = np.abs(f - q)
        pk = A[i][near <= tol].max()
        loc = (near <= p["half"]) & (near > p["skip"])
        out[i] = np.log10(pk / (np.median(A[i][loc]) + 1e-12) + 1e-3)
    return out


def balanced_for(S, C, thr):
    pred = S > thr
    present = C != "0"
    return 0.5 * (pred[present].mean() + (~pred[~present]).mean())
