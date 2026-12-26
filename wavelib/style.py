"""Common look of all figures (colours and font of the CV)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

TEAL = "#4DB79A"
DEEP = "#1F6F5A"
MINT = "#E2F4EE"
INK = "#1E1E1E"
GREY = "#5A5A5A"
LINE = "#C8C8C8"
WARM = "#D9793D"   # single contrast colour, for references and warnings

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.edgecolor": LINE,
    "axes.labelcolor": GREY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.prop_cycle": mpl.cycler(color=[DEEP, TEAL, WARM, GREY]),
    "xtick.color": GREY,
    "ytick.color": GREY,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})

CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "teal", ["#0E2B24", DEEP, TEAL, MINT, "#FFFFFF"])
