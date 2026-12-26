"""Card pictures of the case studies. Each case study has its own picture, drawn from its own data
(not from the theory entry of the same series). Used by make_thumbs.py."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from wavelib import cwru, figs
from wavelib.style import *


def _spectrum_lines(ax, f, A, freqs, xmax):
    ax.plot(f[f <= xmax], A[f <= xmax], color=DEEP, lw=1.0)
    for q in freqs:
        if q <= xmax:
            ax.axvline(q, color=WARM, ls=":", lw=1.2)


def known_program():
    """Case study 2: the program knows the speed and the lines it looks for (dotted)."""
    n = cwru.FILES["inner race"][0]
    f, A = cwru.amplitude_spectrum(cwru.record(n)[:cwru.SEG * 8])
    fr = cwru.SHAFT_HZ[0]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    lines = [k * cwru.FAULT_ORDERS["BPFI"] * fr for k in (1, 2, 3)]
    _spectrum_lines(ax, f, A, lines, 480)
    ax.set_xlim(0, 480)
    return fig, {}


def order_spectrum():
    """Case study 3: the same kind of spectrum, drawn against the order (no speed given)."""
    n = cwru.FILES["ball"][1]
    x = cwru.record(n)
    sp = cwru.estimate_speed(x)
    f, A = cwru.amplitude_spectrum(x[:cwru.SEG * 8])
    o = f / sp
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    m = o <= 6
    ax.plot(o[m], A[m], color=DEEP, lw=1.0)
    ax.set_xlim(0, 6)
    return fig, {}


def envelope_spectrum():
    """Case study 5: envelope spectrum in the band that kurtosis selects, with the defect lines."""
    n = cwru.FILES["inner race"][1]
    fc, bw = cwru.best_band(n)
    e = cwru.envelope(cwru.record(n), fc, bw)
    f, A = cwru.amplitude_spectrum(e[:cwru.ENV_SEG * 6])
    fr = cwru.SHAFT_HZ[1]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    lines = [k * cwru.FAULT_ORDERS["BPFI"] * fr for k in (1, 2, 3)]
    _spectrum_lines(ax, f, A, lines, 400)
    ax.set_xlim(0, 400)
    return fig, {}


def band_map():
    """Case study 6: the kurtosis of every band the learner can choose from."""
    n = cwru.FILES["outer race"][2]
    K = cwru.band_kurtosis_map(cwru.record(n))
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.imshow(K, cmap=CMAP, aspect="auto", origin="lower")
    ax.set_axis_off()
    return fig, {}


def transfer_sketch():
    """Case study 8 (sketch): a measured path, with the coherence shown as a band of confidence."""
    f = np.linspace(5, 80, 800)
    H = sum(a / (1 - (f / fr) ** 2 + 1j * 0.05 * f / fr) for fr, a in ((18, 1.0), (42, 0.8)))
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(f, np.abs(H), color=DEEP)
    ax.fill_between(f, 0, np.abs(H), where=(f > 22) & (f < 33), color=MINT)
    ax.set_xlim(5, 80); ax.set_ylim(0, None)
    return fig, {}


def learned_sketch():
    """Case study 9 (sketch): predicted and measured motion, linear fit against a learned one."""
    t = np.linspace(0, 4, 800)
    true = np.sin(2 * np.pi * 1.2 * t) + 0.4 * np.sin(2 * np.pi * 3.1 * t)
    lin = 0.8 * np.sin(2 * np.pi * 1.2 * t)
    learned = true + 0.05 * np.sin(2 * np.pi * 9 * t)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(t, true, color=LINE, lw=3)
    ax.plot(t, lin, color=WARM, lw=1.2)
    ax.plot(t, learned, color=DEEP, lw=1.2)
    ax.set_xlim(0, 4)
    return fig, {}


def mask_pair():
    """Case study card of the mask: the pattern and the optimised mask, side by side."""
    src, _ = figs.mask_design()
    fig, ax = plt.subplots(1, 2, figsize=(5.4, 3.0))
    for a, panel in zip(ax, (src.axes[0], src.axes[3])):
        im = panel.images[0]
        a.imshow(im.get_array(), cmap=im.get_cmap(), vmin=im.get_clim()[0], vmax=im.get_clim()[1])
        a.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.03)
    return fig, {}


ALL = {"uc2": known_program, "uc3": order_spectrum, "uc5": envelope_spectrum,
       "uc6": band_map, "uc8": transfer_sketch, "uc9": learned_sketch}
