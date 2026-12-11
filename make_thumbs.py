"""Writes the card images of the home page and prints the checked numbers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from wavelib import figs, cards

out = Path(__file__).parent / "images"
out.mkdir(exist_ok=True)

# Every card picture has the same frame, so that the cards of the blog and of
# the series look alike: 5.4 x 3.0 inches (1.8 : 1), saved without cropping.
W, H = 5.4, 3.0
def save_card(fig, path):
    """The picture fills the frame: the empty margins of the figure are cut away,
    and the rest is trimmed to exactly 1.8 : 1 (no white is added)."""
    import io
    from PIL import Image
    fig.set_size_inches(W, H)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=160, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    w, h = im.size
    if w / h > W / H:                        # too wide: trim the sides
        nw = round(h * W / H); x0 = (w - nw) // 2; im = im.crop((x0, 0, x0 + nw, h))
    else:                                    # too tall: trim top and bottom
        nh = round(w * H / W); y0 = (h - nh) // 2; im = im.crop((0, y0, w, y0 + nh))
    im.resize((864, 480), Image.LANCZOS).save(path)
items = {**figs.ALL, **cards.ALL, "wm5": cards.mask_pair}   # the mask card: two panels
for key, fun in items.items():
    fig, numbers = fun()
    for a in fig.axes:                       # plain pictures for the cards
        a.set(title="", xlabel="", ylabel=""); a.set_xticks([]); a.set_yticks([])
        a.xaxis.offsetText.set_visible(False); a.yaxis.offsetText.set_visible(False)
        for txt in list(a.texts): txt.remove()
        if a.get_legend(): a.get_legend().remove()
    save_card(fig, out / f"thumb-{key}.png")
    print(key, {k: (float(f"{v:.5g}") if __import__("numpy").ndim(v) == 0 else [float(f"{a:.4g}") for a in v])
                for k, v in numbers.items()})

# Pictures of the two series
# Signal Processing: a tone and its octave, buried in noise (top), and the
# spectrum in which they stand out as lines (bottom).
import numpy as np
fs = 1000; t = np.arange(fs) / fs
clean = np.sin(2*np.pi*120*t) + 0.5*np.sin(2*np.pi*240*t)
x = clean + 1.6*np.random.default_rng(3).standard_normal(t.size)
f = np.fft.rfftfreq(t.size, 1/fs)
A = 2*np.abs(np.fft.rfft(x*np.hanning(t.size)))/t.size
from wavelib.style import DEEP, WARM, MINT, LINE
fig = plt.figure(figsize=(W, H), facecolor="white")
ax1 = fig.add_axes([0.03, 0.56, 0.94, 0.38]); ax2 = fig.add_axes([0.03, 0.08, 0.94, 0.40])
for a in (ax1, ax2): a.set_axis_off()
ax1.plot(t, x, color=LINE, lw=0.7); ax1.plot(t, clean, color=DEEP, lw=1.6); ax1.set_xlim(0, 0.25)
m = f <= 320
ax2.fill_between(f[m], 0, A[m], color=MINT, lw=0); ax2.plot(f[m], A[m], color=DEEP, lw=1.1)
for fr in (120, 240):
    ax2.plot([fr], [A[np.argmin(abs(f-fr))]], "o", color=WARM, ms=5)
ax2.set_xlim(0, 320); ax2.set_ylim(0, None)
save_card(fig, out / "series-signal.png")

# Wave Modelling: a rectangular plate, meshed with triangles, bent into a vibration mode.
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation
DEEP, WARM = "#1F6F5A", "#D9793D"
cmap = LinearSegmentedColormap.from_list("cw", [DEEP, "#FFFFFF", WARM])
Lx, Ly = 2.0, 1.0
nx, ny = 64, 32
X, Y = np.meshgrid(np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1))
rng = np.random.default_rng(5)
inside = (X.ravel() > 0) & (X.ravel() < Lx) & (Y.ravel() > 0) & (Y.ravel() < Ly)
xs = X.ravel() + 0.004 * rng.standard_normal(X.size) * inside   # a real mesh is not regular
ys = Y.ravel() + 0.004 * rng.standard_normal(X.size) * inside
tri = Triangulation(xs, ys, Triangulation(X.ravel(), Y.ravel()).triangles)
Z = np.sin(4*np.pi*xs/Lx) * np.sin(2*np.pi*ys/Ly)                # mode shape
fig = plt.figure(figsize=(W, H), facecolor="white")
ax = fig.add_axes([-0.12, -0.22, 1.26, 1.44], projection="3d")
ax.set_axis_off(); ax.view_init(elev=40, azim=-62)
ax.plot_trisurf(tri, 0.45 * Z, cmap=cmap, vmin=-1, vmax=1, linewidth=0.2, edgecolor="#3A3A3A", shade=False)
ax.set_box_aspect((Lx, Ly, 0.7))
# the plate fills the frame: the picture is cropped to the plate, then to 1.8 : 1
import io
buf = io.BytesIO(); fig.savefig(buf, dpi=160, format="png", facecolor="white"); plt.close(fig)
from PIL import Image
im = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
yy, xx = np.where(im < 245)
x0, x1, y0, y1 = xx.min(), xx.max(), yy.min(), yy.max()
w, h = x1 - x0, y1 - y0
x0, x1, y0, y1 = x0 - .02*w, x1 + .02*w, y0 - .02*h, y1 + .02*h
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
if (x1 - x0) / (y1 - y0) < 1.8: x0, x1 = cx - .9*(y1 - y0), cx + .9*(y1 - y0)
else: y0, y1 = cy - (x1 - x0) / 3.6, cy + (x1 - x0) / 3.6
full = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
full.crop((int(x0), int(y0), int(x1), int(y1))).resize((864, 480), Image.LANCZOS).save(out / "series-waves.png")
print("series pictures written")
