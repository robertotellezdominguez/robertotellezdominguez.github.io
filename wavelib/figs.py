"""Figures of the entries. Every function returns (figure, numbers).

Sections follow the entries:
  Signal Analysis   1 spectrum, 2 beyond the spectrum, 3 transfer functions, 4 machine learning
  Wave Modelling    1 modes, 2 transmission, 3 bands, 4 gratings, 5 design, 6 monitoring
"""
import functools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal
from scipy.linalg import eig, eigh
from scipy.optimize import minimize
from .style import TEAL, DEEP, MINT, INK, GREY, LINE, WARM, CMAP


def amplitude_spectrum(x, fs):
    """One-sided amplitude spectrum with a Hann window: a tone of amplitude A gives a peak A."""
    w = signal.windows.hann(x.size, sym=False)
    return np.fft.rfftfreq(x.size, 1 / fs), 2 * np.abs(np.fft.rfft(x * w)) / w.sum()


def envelope_spectrum(x, fs, band=(2300, 3900)):
    """Band-pass, envelope by the Hilbert transform, spectrum of the envelope."""
    sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
    env -= env.mean()
    A = 2 * np.abs(np.fft.rfft(env)) / len(env)
    return np.fft.rfftfreq(len(env), 1 / fs), A


# ===================================================== Signal Analysis 1
# Three machines in one room: shaft speed in rpm and the colour of their marks.
MACHINES = {"pump": (1480, TEAL), "fan": (990, WARM), "compressor": (2900, GREY)}


def machine_room(fs=2000, T=16.0, seed=4):
    """Floor vibration in a room with three machines; the fan is out of balance."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(T * fs)) / fs
    x = np.zeros_like(t)
    parts = [("pump", 1, .10), ("pump", 2, .06), ("pump", 7, .08),        # 7 vanes
             ("fan", 1, .55), ("fan", 2, .05), ("fan", 6, .07),           # 6 blades
             ("compressor", 1, .08), ("compressor", 2, .12), ("compressor", 3, .04)]
    for name, n, a in parts:
        x += a * np.sin(2 * np.pi * n * MACHINES[name][0] / 60 * t + rng.uniform(0, 2 * np.pi))
    x += rng.standard_normal(t.size)
    f, A = amplitude_spectrum(x, fs)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.2), layout="constrained",
                           gridspec_kw=dict(height_ratios=[1, 1.6]))
    m = t < 0.5
    ax[0].plot(t[m], x[m], lw=.7, color=DEEP)
    ax[0].set(title="Vibration measured on the floor: it looks like noise",
              xlabel="time (s)", ylabel="acceleration")
    m = (f > 2) & (f <= 200)
    ax[1].plot(f[m], A[m], lw=1.1, color=DEEP)
    ax[1].fill_between(f[m], 0, A[m], color=TEAL, alpha=.35, lw=0)
    top = A[m].max() * 1.15
    for j, (name, (rpm, col)) in enumerate(MACHINES.items()):
        f1 = rpm / 60
        ks = np.arange(1, int(200 / f1) + 1)
        ax[1].plot(ks * f1, np.full(ks.size, top * (1 + .08 * j)), "v", ms=5, color=col, ls="none",
                   label=f"{name}, {rpm} rpm: multiples of {f1:.2f} Hz")
    i = np.argmax(A[m])
    ax[1].set(ylim=(0, top * 1.3), xlim=(0, 200), xlabel="frequency (Hz)", ylabel="amplitude",
              title="Its spectrum: lines, each at a multiple of one machine's speed")
    ax[1].legend(loc="center right", fontsize=8.5)
    second = np.sort(A[m])[-2]
    return fig, dict(peak=f[m][i], fan=990 / 60, resolution=1 / T, ratio=A[m][i] / second)


# ===================================================== Signal Analysis 2
@functools.lru_cache(maxsize=1)
def plant_recording(fs=16_000, T=8.0, seed=7):
    """A microphone in the plant room. A pump runs up from 15 to 25 Hz in five
    seconds and stays there; mains hum; a bearing of the pump clicks."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(T * fs)) / fs
    fp = np.where(t < 5, 15 + 2 * t, 25.0)                  # shaft speed of the pump (Hz)
    ph = 2 * np.pi * np.cumsum(fp) / fs
    x = .6 * np.sin(ph) + .3 * np.sin(2 * ph + 1) + .4 * np.sin(5 * ph + 2)   # shaft, 2x, 5 vanes
    x += .35 * np.sin(2 * np.pi * 50 * t) + .2 * np.sin(2 * np.pi * 100 * t + .5)
    ratio = 3.05                                            # ball-pass rate / shaft speed
    hits = np.flatnonzero(np.diff(np.floor(np.cumsum(ratio * fp) / fs)) > 0) + 1
    tau = np.arange(400) / fs
    ring = np.exp(-900 * tau) * np.sin(2 * np.pi * 3100 * tau)
    clicks = np.zeros_like(t)
    for i in hits + np.round(rng.normal(0, 2, hits.size)).astype(int):   # slight slip
        seg = clicks[i:i + ring.size]
        seg += (1 + .1 * rng.standard_normal()) * ring[:seg.size]
    x += .2 * clicks + .02 * rng.standard_normal(t.size)
    return t, x, fp, ratio, fs


def beyond_spectrogram():
    t, x, fp, ratio, fs = plant_recording()
    xd, fsd = signal.resample_poly(x, 1, 16), fs / 16
    f, A = amplitude_spectrum(xd, fsd)
    fs_, tt, S = signal.spectrogram(xd, fsd, nperseg=1024, noverlap=960)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.0), layout="constrained",
                           gridspec_kw=dict(height_ratios=[1, 1.5]))
    m = f <= 140
    ax[0].plot(f[m], A[m], lw=.9, color=INK)
    ax[0].set(xlim=(0, 140), xlabel="frequency (Hz)", ylabel="amplitude",
              title="Spectrum of the whole record: what moves is smeared, the hum is sharp")
    ax[1].pcolormesh(tt, fs_, np.log10(S + 1e-9), cmap=CMAP.reversed(), shading="auto",
                     rasterized=True, vmin=np.log10(S.max()) - 4)
    ax[1].set(ylim=(0, 140), xlabel="time (s)", ylabel="frequency (Hz)",
              title="Spectrogram: the pump runs up, then stays")
    return fig, dict(smear=10.0, df=fsd / 1024, dt=(1024 - 960) / fsd)


def beyond_filter():
    t, x, fp, ratio, fs = plant_recording()
    steady = t >= 5
    f, A = amplitude_spectrum(x[steady], fs)
    sos = signal.butter(4, (2300, 3900), btype="bandpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x)
    m = (t >= 6) & (t < 6.25)
    fig, ax = plt.subplots(3, 1, figsize=(7.4, 5.8), layout="constrained")
    ax[0].semilogy(f[1:] / 1e3, A[1:], lw=.6, color=GREY)
    ax[0].axvspan(2.3, 3.9, color=MINT)
    ax[0].set(xlim=(0, 8), ylim=(1e-6, 1), xlabel="frequency (kHz)", ylabel="amplitude",
              title="Spectrum: tones below 200 Hz, a faint bump around 3 kHz (shaded band)")
    ax[1].plot((t[m] - 6) * 1e3, x[m], lw=.6, color=GREY)
    ax[1].set(ylabel="pressure", title="The recording: only the slow tones are visible")
    ax[2].plot((t[m] - 6) * 1e3, xf[m], lw=.6, color=DEEP)
    ax[2].set(xlabel="time (ms)", ylabel="pressure", title="After a band-pass filter: regular clicks")
    pk, _ = signal.find_peaks(np.abs(signal.hilbert(xf[m])), height=.05, distance=int(fs / 150))
    return fig, dict(clicks=len(pk), expected=ratio * 25 * .25,
                     rms_ratio=np.std(x[m]) / np.std(xf[m]))


def morlet_cwt(x, fs, freqs, w0=6.0):
    """Continuous wavelet transform with analytic Morlet wavelets. A tone of
    amplitude A at a frequency of the list gives magnitude A."""
    X = np.fft.fft(x)
    om = 2 * np.pi * np.fft.fftfreq(x.size, 1 / fs)
    out = np.empty((freqs.size, x.size), complex)
    for i, f in enumerate(freqs):
        s = w0 / (2 * np.pi * f)
        out[i] = 2 * np.fft.ifft(X * np.exp(-.5 * (s * om - w0) ** 2) * (om > 0))
    return out


def beyond_wavelet(w0=6.0):
    t, x, fp, ratio, fs = plant_recording()
    t0, t1 = 5.5, 5.8
    fig, ax = plt.subplots(3, 1, figsize=(7.4, 7.0), sharex=True, layout="constrained")
    for a, n, name in ((ax[0], 4096, "Long window (256 ms): sharp tones, smeared clicks"),
                       (ax[1], 128, "Short window (8 ms): separate clicks, the tones are gone")):
        f, tt, S = signal.spectrogram(x, fs, nperseg=n, noverlap=n - 32)
        k = (tt >= t0) & (tt <= t1)
        g = f >= 12
        L = np.log10(S[np.ix_(g, k)] + 1e-12)
        a.pcolormesh((tt[k] - t0) * 1e3, f[g], L, cmap=CMAP.reversed(), shading="auto",
                     rasterized=True, vmin=L.max() - 5, vmax=L.max())
        a.set(yscale="log", ylim=(15, 6000), ylabel="frequency (Hz)", title=name)
    i0, i1 = int((t0 - .2) * fs), int((t1 + .2) * fs)
    freqs = np.geomspace(15, 6000, 90)
    W = np.abs(morlet_cwt(x[i0:i1], fs, freqs, w0))
    keep = slice(int(.2 * fs), int(.2 * fs) + int((t1 - t0) * fs), 8)
    L = np.log10(W[:, keep] + 1e-6)
    tw = np.arange(W.shape[1])[keep] / fs - .2
    ax[2].pcolormesh(tw * 1e3, freqs, L, cmap=CMAP.reversed(), shading="auto", rasterized=True,
                     vmin=L.max() - 2.5, vmax=L.max())
    ax[2].set(yscale="log", ylim=(15, 6000), ylabel="frequency (Hz)", xlabel="time (ms)",
              title="Wavelets: a window for each frequency, both are visible")
    return fig, dict(df_long=fs / 4096, df_short=fs / 128, df_wavelet_25=25 / w0,
                     dt_wavelet_3100=w0 / (2 * np.pi * 3100) * 1e3)


def beyond_envelope():
    t, x, fp, ratio, fs = plant_recording()
    xs = x[t >= 5]
    f, A = amplitude_spectrum(xs, fs)
    fe, E = envelope_spectrum(xs, fs)
    bp = ratio * 25
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.8), layout="constrained", sharex=True)
    m = f < 330
    ax[0].plot(f[m], A[m], lw=.9, color=GREY)
    ax[0].set(ylabel="amplitude", title="Spectrum of the steady part: shaft, vanes and hum")
    m = fe < 330
    ax[1].plot(fe[m], E[m], lw=1.0)
    for a in ax:
        for k in (1, 2, 3, 4):
            a.axvline(k * bp, color=WARM, ls=":", lw=1.2)
    ax[1].set(xlabel="frequency (Hz)", ylabel="amplitude", xlim=(0, 330),
              title="Spectrum of the envelope: the clicks repeat 3.05 times per revolution")
    sel = (fe > 60) & (fe < 90)
    return fig, dict(predicted=bp, observed=fe[sel][np.argmax(E[sel])], resolution=fs / xs.size)


# ===================================================== Signal Analysis 3
def floor_path(fs=500, T=240.0, nperseg=1024, seed=11):
    """Vibration at the foot of a machine (input) and on an office floor (output).
    The floor also moves for reasons that have nothing to do with the machine."""
    rng = np.random.default_rng(seed)
    modes = [(18.0, .03, 1.0), (42.0, .03, .6)]      # frequency (Hz), damping ratio, participation
    num, den = np.zeros(1), np.ones(1)
    for f0, z, a in modes:                            # sum of single-mode fractions
        w = 2 * np.pi * f0
        b, c = np.array([a * w * w]), np.array([1, 2 * z * w, w * w])
        num, den = np.polyadd(np.polymul(num, c), np.polymul(b, den)), np.polymul(den, c)
    bd, ad = signal.bilinear(num, den, fs)
    n = int(T * fs)
    sos = signal.butter(4, (3, 90), btype="bandpass", fs=fs, output="sos")
    x = signal.sosfilt(sos, rng.standard_normal(n))
    other = signal.sosfilt(signal.butter(4, (26, 34), btype="bandpass", fs=fs, output="sos"),
                           rng.standard_normal(n)) * 1.6 + .02 * rng.standard_normal(n)
    y = signal.lfilter(bd, ad, x) + other
    xm = x + .01 * rng.standard_normal(n)              # sensor noise
    f, Pxx = signal.welch(xm, fs, nperseg=nperseg)
    _, Pxy = signal.csd(xm, y, fs, nperseg=nperseg)
    _, Pyy = signal.welch(y, fs, nperseg=nperseg)
    _, C = signal.coherence(xm, y, fs, nperseg=nperseg)
    H1 = Pxy / Pxx
    _, Htrue = signal.freqz(bd, ad, worN=f, fs=fs)
    w = signal.windows.hann(nperseg, sym=False)        # one segment only
    H_one = np.fft.rfft(y[:nperseg] * w) / np.fft.rfft(xm[:nperseg] * w)
    fig, ax = plt.subplots(3, 1, figsize=(7.4, 6.6), sharex=True, layout="constrained")
    m = (f > 2) & (f < 80)
    ax[0].semilogy(f[m], np.abs(H_one[m]), lw=.6, color=WARM, label="one segment")
    ax[0].semilogy(f[m], np.abs(Htrue[m]), lw=3, color=LINE, label="true path")
    ax[0].semilogy(f[m], np.abs(H1[m]), lw=1.2, color=DEEP, label=f"averaged over {2 * n // nperseg - 1} segments")
    ax[0].set(ylabel="|H|", title="Transfer function from the machine foot to the office floor")
    ax[0].legend(loc="lower left", ncols=3, fontsize=8.5)
    ax[1].plot(f[m], C[m])
    ax[1].set(ylim=(0, 1.05), ylabel="coherence",
              title="Coherence: low where something else moves the floor, or the path transmits little")
    ax[2].semilogy(f[m], Pyy[m], color=GREY, lw=1, label="office floor")
    ax[2].semilogy(f[m], (C * Pyy)[m], color=DEEP, lw=1.2, label="part explained by the machine")
    ax[2].fill_between(f[m], (C * Pyy)[m], Pyy[m], color=MINT, lw=0)
    ax[2].set(xlabel="frequency (Hz)", ylabel="power spectral density",
              title="Coherent output power: how much of the office vibration comes from the machine")
    ax[2].legend(loc="lower left", ncols=2, fontsize=8.5)
    good = m & (C > .9)
    band = (f > 2) & (f < 80)
    return fig, dict(averages=2 * n // nperseg - 1,
                     err=np.max(np.abs(np.abs(H1[good]) / np.abs(Htrue[good]) - 1)),
                     share=(C * Pyy)[band].sum() / Pyy[band].sum())


# ===================================================== Signal Analysis 4
def _simulate(force, g, m, c, fs, sub=4):
    """m y'' + c y' + g(y) = force, fourth-order Runge-Kutta, force held over each sample."""
    h = 1 / (fs * sub)
    y = v = 0.0
    out = np.empty(force.size)
    for i, F in enumerate(force):
        for _ in range(sub):
            a1 = (F - c * v - g(y)) / m
            y2, v2 = y + .5 * h * v, v + .5 * h * a1
            a2 = (F - c * v2 - g(y2)) / m
            y3, v3 = y + .5 * h * v2, v + .5 * h * a2
            a3 = (F - c * v3 - g(y3)) / m
            y4, v4 = y + h * v3, v + h * a3
            a4 = (F - c * v4 - g(y4)) / m
            y += h / 6 * (v + 2 * v2 + 2 * v3 + v4)
            v += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        out[i] = y
    return out


def nonlinear_mount(fs=1000, T=40.0, seed=5):
    """A machine on rubber mounts that stiffen at large deflection."""
    from sklearn.preprocessing import SplineTransformer
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(seed)
    m, wn, z = 1.0, 2 * np.pi * 12, .08                # rubber is well damped
    k, c = m * wn ** 2, 2 * z * m * wn
    k3 = k / 4                                        # at y = 2 the mount is twice as stiff
    g_true = lambda y: k * y + k3 * y ** 3
    n = int(T * fs)
    sos = signal.butter(4, 40, fs=fs, output="sos")
    base = signal.sosfilt(sos, rng.standard_normal(n))
    base /= base.std()

    def record(scale):
        F = scale * k * base
        y = _simulate(F, g_true, m, c, fs, sub=2)
        return F, y + .002 * np.abs(y).max() * rng.standard_normal(n)

    def regress(F, y, features):
        # differentiating amplifies sensor noise, so the record is low-passed first
        # (zero phase, above the band of the motion); central differences at
        # 1000 samples per second are then accurate to half a percent
        y = signal.sosfiltfilt(signal.butter(4, 100, fs=fs, output="sos"), y)
        h = 1 / fs
        v = (y[2:] - y[:-2]) / (2 * h)
        a = (y[2:] - 2 * y[1:-1] + y[:-2]) / h ** 2
        X = np.column_stack([a, v, features(y[1:-1])])
        return Ridge(alpha=1e-6, fit_intercept=False).fit(X, F[1:-1]).coef_

    F_lo, y_lo = record(.08)                          # commissioning test: small motion
    mL, cL, kL = regress(F_lo, y_lo, lambda y: y[:, None])
    F_hi, y_hi = record(.6)                           # operation: large motion
    half = n // 2
    st = SplineTransformer(n_knots=10, degree=3, extrapolation="linear").fit(y_hi[:half, None])
    coef = regress(F_hi[:half], y_hi[:half], lambda y: st.transform(y[:, None]))
    mN, cN, wN = coef[0], coef[1], coef[2:]
    grid = np.linspace(y_hi.min() * 1.3, y_hi.max() * 1.3, 2001)
    gN = st.transform(grid[:, None]) @ wN
    gN -= np.interp(0.0, grid, gN)                    # no force at rest
    Ft = F_hi[half:]
    pred_lin = _simulate(Ft, lambda y: kL * y, mL, cL, fs, sub=2)
    pred_ml = _simulate(Ft, lambda y: np.interp(y, grid, gN), mN, cN, fs, sub=2)
    meas = y_hi[half:]
    nrmse = lambda p: np.sqrt(np.mean((p - meas) ** 2)) / meas.std()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained",
                           gridspec_kw=dict(width_ratios=[1, 1.6]))
    lim = np.quantile(np.abs(y_hi), .995)
    s = (grid > -lim) & (grid < lim)
    ax[0].plot(grid[s], g_true(grid[s]) / k, lw=3, color=LINE, label="true")
    ax[0].plot(grid[s], kL * grid[s] / k, color=WARM, ls="--", label="linear model")
    ax[0].plot(grid[s], gN[s] / k, color=DEEP, label="learned")
    ax[0].set(xlabel="deflection", ylabel="force / k", title="Restoring force of the mount")
    ax[0].legend(fontsize=8.5)
    tt = np.arange(meas.size) / fs
    w = (tt > 4) & (tt < 6)
    ax[1].plot(tt[w], meas[w], lw=3, color=LINE, label="measured")
    ax[1].plot(tt[w], pred_lin[w], lw=1, color=WARM, label="linear transfer function")
    ax[1].plot(tt[w], pred_ml[w], lw=1.1, color=DEEP, label="learned model")
    ax[1].set(xlabel="time (s)", ylabel="deflection", title="Prediction on data not used for fitting")
    ax[1].legend(loc="lower left", ncols=3, fontsize=8)
    err_g = np.max(np.abs(gN[s] - g_true(grid[s]))) / np.max(np.abs(g_true(grid[s])))
    return fig, dict(nrmse_linear=nrmse(pred_lin), nrmse_learned=nrmse(pred_ml), err_g=err_g,
                     mass=mN, damping=cN / c, k_linear=kL / k)


def novelty(seed=2):
    """Known conditions from the manual, and a defect that is not in it."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(seed)
    centres = {"healthy": (1.0, .3), "unbalance": (5.0, .4), "outer race": (1.3, 2.4)}
    spread = np.array([.35, .18])
    X = np.vstack([rng.normal(c, spread, (150, 2)) for c in centres.values()])
    y = np.repeat(np.arange(len(centres)), 150)
    tr = rng.random(len(y)) < .7
    new = rng.normal((6.2, 1.2), spread, (60, 2))
    clf = LogisticRegression(C=10, max_iter=2000).fit(X[tr], y[tr])
    conf = clf.predict_proba(new).max(1)
    gm = GaussianMixture(3, covariance_type="full", random_state=0).fit(X[tr])
    thr = np.quantile(gm.score_samples(X[tr]), .01)
    flagged = gm.score_samples(new) < thr
    false_alarm = np.mean(gm.score_samples(X[~tr]) < thr)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.5), layout="constrained")
    gx, gy = np.meshgrid(np.linspace(0, 7.5, 300), np.linspace(-.3, 3.3, 300))
    Z = clf.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax[0].contourf(gx, gy, Z, levels=[-.5, .5, 1.5, 2.5], colors=["#F4F4F4", "#E8F6F0", "#EDEDED"])
    for (name, _), col in zip(centres.items(), (GREY, TEAL, DEEP)):
        k = y == list(centres).index(name)
        ax[0].plot(*X[k].T, "o", ms=2.5, color=col, label=name)
    ax[0].plot(*new.T, "x", ms=4, color=WARM, label="new defect")
    ax[0].set(xlabel="vibration at 1× shaft speed", ylabel="envelope at bearing frequencies",
              title="A classifier must choose a known class")
    ax[0].legend(fontsize=7.5, loc="upper right")
    s_known, s_new = gm.score_samples(X[~tr]), gm.score_samples(new)
    bins = np.linspace(min(s_new.min(), s_known.min()), s_known.max(), 40)
    ax[1].hist(s_known, bins, color=TEAL, alpha=.8, label="known conditions")
    ax[1].hist(s_new, bins, color=WARM, alpha=.8, label="new defect")
    ax[1].axvline(thr, color=INK, ls=":", lw=1)
    ax[1].set(xlabel="how typical (log-likelihood)", yticks=[], title="A novelty score can say 'none of them'")
    ax[1].legend(fontsize=7.5, loc="upper left")
    return fig, dict(confident=np.mean(conf > .9), flagged=flagged.mean(), false_alarm=false_alarm)


def leakage(bearings=24, segs=40, seed=0):
    """Synthetic data: each bearing has its own signature besides its condition."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(bearings) % 2, segs); g = np.repeat(np.arange(bearings), segs)
    own = rng.normal(0, 1.6, (bearings, 8))[g]
    X = own + rng.normal(0, 0.5, (len(y), 8)); X[:, 0] += 2.6 * y
    clf = RandomForestClassifier(200, random_state=0, n_jobs=1)
    s1 = cross_val_score(clf, X, y, cv=StratifiedKFold(6, shuffle=True, random_state=0))
    s2 = cross_val_score(clf, X, y, groups=g, cv=GroupKFold(6))
    fig, ax = plt.subplots(figsize=(7.4, 2.6), layout="constrained")
    for i, (s, c) in enumerate([(s1, LINE), (s2, TEAL)]):
        ax.barh(i, s.mean(), color=c, height=.55)
        ax.plot(s, np.full(len(s), i), "o", ms=4, color=INK, alpha=.6)
    ax.axvline(.5, color=WARM, ls=":")
    ax.text(.49, .5, "guessing", color=WARM, fontsize=8.5, va="center", ha="right")
    ax.set_yticks([0, 1], ["segments split at random", "unseen bearings"])
    ax.set(xlim=(0, 1.02), xlabel="accuracy", title="Same data, same model, two ways of testing")
    return fig, dict(random=s1.mean(), grouped=s2.mean())


# ===================================================== Wave Modelling 1
def circle_waves(numbers=(5, 7), R=1.0, height=0.17):
    """Standing waves drawn around a circle. A number that is not whole leaves a gap."""
    th = np.linspace(0, 2 * np.pi, 1200)
    fig, axes = plt.subplots(1, len(numbers), figsize=(3.7 * len(numbers), 3.9),
                             layout="constrained", squeeze=False)
    gaps = []
    for ax, n in zip(axes[0], numbers):
        r1, r2 = R + height * np.cos(n * th), R - height * np.cos(n * th)
        ax.fill(np.r_[r1 * np.sin(th), (r2 * np.sin(th))[::-1]],
                np.r_[r1 * np.cos(th), (r2 * np.cos(th))[::-1]], color=MINT, lw=0)
        ax.plot(R * np.sin(th), R * np.cos(th), color=LINE, lw=1.1)
        ax.plot(r2 * np.sin(th), r2 * np.cos(th), color=TEAL, lw=0.9, ls=(0, (4, 3)))
        ax.plot(r1 * np.sin(th), r1 * np.cos(th), color=DEEP, lw=2.0)
        gap = abs(r1[-1] - r1[0])
        if gap > 1e-9:
            ax.plot([0, 0], [r1[0], r1[-1]], color=WARM, lw=2.5)
        gaps.append(gap)
        a = (np.round(2.0 * n / np.pi - 0.5) + 0.5) * np.pi / n
        ax.plot([0, R * np.sin(a)], [0, R * np.cos(a)], color=GREY, lw=0.8)
        ax.text(0.5 * R * np.sin(a) + .05, 0.5 * R * np.cos(a) + .04, "R", color=GREY, fontsize=10)
        ax.set(aspect="equal", title=f"frequency  ω = {n:g} c / R" if gap < 1e-9 else f"{n:g} waves: does not close")
        ax.axis("off")
    return fig, dict(largest_gap=max(gaps))


def beam_fe(N=40, EI=None):
    """Cantilever of height 1 and mass 1 per length, beam elements; base clamped.
    EI: stiffness of each element (default 1). Degrees of freedom of each node:
    displacement, rotation. Returns K, M without the clamped node, and the
    stiffness matrices of the single elements (for sensitivities)."""
    h = 1.0 / N
    EI = np.ones(N) if EI is None else np.asarray(EI, float)
    ke = np.array([[12, 6*h, -12, 6*h], [6*h, 4*h*h, -6*h, 2*h*h],
                   [-12, -6*h, 12, -6*h], [6*h, 2*h*h, -6*h, 4*h*h]]) / h**3
    me = np.array([[156, 22*h, 54, -13*h], [22*h, 4*h*h, 13*h, -3*h*h],
                   [54, 13*h, 156, -22*h], [-13*h, -3*h*h, -22*h, 4*h*h]]) * h / 420
    K = np.zeros((2*N + 2, 2*N + 2)); M = np.zeros_like(K)
    parts = []
    for e in range(N):
        d = slice(2*e, 2*e + 4)
        Ke = np.zeros_like(K); Ke[d, d] = ke
        parts.append(Ke[2:, 2:])
        K += EI[e] * Ke; M[d, d] += me
    return K[2:, 2:], M[2:, 2:], parts, h


def column_modes(modes=4, N=40):
    """Bending modes of a uniform column clamped at its base (beam elements)."""
    K, M, _, h = beam_fe(N)
    lam, U = eigh(K, M)
    w = np.sqrt(lam[:modes])
    beta = np.array([1.875104068711961, 4.694091132974175, 7.854757438237613, 10.99554073487547])
    exact = beta[:modes] ** 2
    s = np.linspace(0, 1, 400)
    fig, axes = plt.subplots(1, modes, figsize=(7.4, 3.6), sharey=True, layout="constrained")
    for i, ax in enumerate(axes):
        u = np.r_[0, U[0::2, i]]
        r = np.r_[0, U[1::2, i]]
        e = np.minimum((s / h).astype(int), N - 1); x = s / h - e
        H = [1 - 3*x**2 + 2*x**3, h*(x - 2*x**2 + x**3), 3*x**2 - 2*x**3, h*(-x**2 + x**3)]
        y = H[0]*u[e] + H[1]*r[e] + H[2]*u[e+1] + H[3]*r[e+1]
        y = 0.28 * y / np.abs(y).max() * np.sign(y[-1])
        ax.fill_betweenx(s, y, -y, color=MINT, lw=0)
        ax.plot([0, 0], [0, 1], color=LINE, lw=1.2)
        ax.plot(-y, s, color=TEAL, lw=0.9, ls=(0, (4, 3)))
        ax.plot(y, s, color=DEEP, lw=2.4, solid_capstyle="round")
        z = np.flatnonzero(np.diff(np.sign(y[5:])) != 0) + 5
        ax.plot(np.zeros(len(z)), s[z], "o", ms=5, mfc="white", mec=DEEP, mew=1.2)
        ax.fill_between([-0.42, 0.42], -0.06, 0, color="#DDDDDD", lw=0)
        ax.set(xlim=(-0.45, 0.45), ylim=(-0.07, 1.04))
        ax.set_title("1" if i == 0 else f"{w[i]/w[0]:.3g}", loc="center")
        ax.axis("off")
    return fig, dict(rel_error=np.abs(w / exact - 1).max(), ratios=w / w[0])


def ring(N=24, L=1.0):
    """Closed string with linear finite elements (wave speed 1)."""
    h = L / N
    K = np.zeros((N, N)); M = np.zeros((N, N))
    for e in range(N):
        i, j = e, (e + 1) % N
        K[np.ix_([i, j], [i, j])] += np.array([[1, -1], [-1, 1]]) / h
        M[np.ix_([i, j], [i, j])] += np.array([[2, 1], [1, 2]]) * h / 6
    lam = np.sort(eigh(K, M, eigvals_only=True))
    n = np.arange(-N // 2 + 1, N // 2 + 1)
    kh = 2 * np.pi * n / N
    lam_dft = np.sort(6 / h ** 2 * (1 - np.cos(kh)) / (2 + np.cos(kh)))
    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    s = np.linspace(0, np.pi, 300)
    ax.plot(s / np.pi, s / np.pi, color=LINE, label="exact circle")
    ax.plot(s / np.pi, np.sqrt(6 * (1 - np.cos(s)) / (2 + np.cos(s))) / np.pi,
            color=TEAL, label="formula from the Fourier transform of the mesh")
    uniq = np.sqrt(np.maximum(lam, 0))[[0] + list(range(1, N, 2))]
    ax.plot(np.arange(len(uniq)) * 2 / N, uniq * h / np.pi, "o", ms=5, color=DEEP,
            label=f"finite elements, {N} elements")
    ax.set(xlabel="wavenumber / Nyquist wavenumber of the mesh",
           ylabel="frequency (same units)", title="A mesh is a sampling")
    ax.legend(loc="upper left")
    return fig, dict(max_diff=np.abs(lam - lam_dft).max() / lam_dft.max())


# ===================================================== Wave Modelling 2
def panel_duct_matrices(k, L=.8, A=.01, m=.05, c0=343.0, rho=1.2, N=80):
    """A panel (mass m, stiffness k, area A) closing one end of a rigid duct of
    length L; pressure p by linear elements. Unknowns: panel displacement w
    (positive into the duct), then the pressure at the nodes. (K - w^2 M) z = f."""
    h = L / N
    Kf = np.zeros((N + 1, N + 1)); Mf = np.zeros_like(Kf)
    for e in range(N):
        d = slice(e, e + 2)
        Kf[d, d] += np.array([[1, -1], [-1, 1]]) / h
        Mf[d, d] += np.array([[2, 1], [1, 2]]) * h / 6
    K = np.zeros((N + 2, N + 2), complex); M = np.zeros_like(K)
    K[0, 0], M[0, 0] = k, m
    K[0, 1] = A                       # the pressure at the panel pushes it back
    K[1:, 1:] = A * Kf
    M[1:, 1:] = A * Mf / c0 ** 2
    M[1, 0] = -rho * A                # the panel's acceleration drives the air
    return K, M


def panel_duct(L=.8, A=.01, m=.05, c0=343.0, rho=1.2):
    fd = c0 / (2 * L)
    fps = np.linspace(40, 420, 140)
    coupled = []
    for fp in fps:
        K, M = panel_duct_matrices(m * (2 * np.pi * fp) ** 2, L, A, m, c0, rho)
        lam = eig(K, M, right=False)
        lam = np.sort(lam.real[np.isfinite(lam) & (lam.real > 1)])
        coupled.append(np.sqrt(lam[:3]) / (2 * np.pi))
    coupled = np.array(coupled)
    fp0 = 150.0
    k0 = m * (2 * np.pi * fp0) ** 2
    f = np.linspace(20, 520, 2000)
    Kc, Mc = panel_duct_matrices(k0 * (1 + .02j), L, A, m, c0 * (1 + .005j), rho)
    rhs = np.zeros(Kc.shape[0]); rhs[0] = 1.0
    p_end = np.array([np.linalg.solve(Kc - (2 * np.pi * fi) ** 2 * Mc, rhs)[-1] for fi in f])
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained")
    ax[0].plot(fps, fps, color=LINE, ls="--", lw=1)
    for n in (1, 2):
        ax[0].axhline(n * fd, color=LINE, ls="--", lw=1)
    for j in range(3):
        ax[0].plot(fps, coupled[:, j], color=DEEP, lw=1.6)
    ax[0].set(xlim=(40, 420), ylim=(0, 470), xlabel="panel alone (Hz)", ylabel="coupled system (Hz)",
              title="Frequencies: dashed, each part alone")
    ax[1].plot(f, 20 * np.log10(np.abs(p_end) / 2e-5), color=DEEP, lw=1.2)
    for x in (fp0, fd, 2 * fd):
        ax[1].axvline(x, color=WARM, ls=":", lw=1)
    ax[1].set(xlabel="frequency (Hz)", ylabel="dB re 20 µPa per newton",
              title="Sound at the far end, per newton on the panel")
    # checks: the duct alone, and the panel on a closed volume of air at low frequency
    K, M = panel_duct_matrices(0.0, L, A, m, c0, rho)
    lam_f = np.sort(eigh(K[1:, 1:].real, M[1:, 1:].real, eigvals_only=True))
    duct_err = abs(np.sqrt(lam_f[1]) / (2 * np.pi) / fd - 1)
    k_air = rho * c0 ** 2 * A ** 2 / (A * L)
    m_air = rho * A * L / 3
    spring = np.sqrt((m * (2 * np.pi * 40) ** 2 + k_air) / (m + m_air)) / (2 * np.pi)
    return fig, dict(duct_err=duct_err, low=coupled[0, 0], spring=spring, fd=fd)


# ===================================================== Wave Modelling 3
def resonant_chain(wr=0.55, mu=0.5, cells=20, eta=0.004):
    """Chain of unit masses and springs, a resonator on every mass."""
    s = np.roots([1, -(4 + (1 + mu) * wr ** 2), 4 * wr ** 2])
    lo = np.sqrt(s.min())
    w = np.unique(np.r_[np.linspace(0.01, 2.6, 2600), lo - np.logspace(-9, -1, 300)])
    meff = 1 + mu * wr ** 2 / (wr ** 2 - w ** 2)
    cosq = 1 - w ** 2 * meff / 2
    ok = np.abs(cosq) <= 1
    q = np.where(ok, np.arccos(np.clip(cosq, -1, 1)), np.nan)
    hi = wr * np.sqrt(1 + mu)
    top = w[ok].max()
    tr = np.empty_like(w)
    for i, wi in enumerate(w):
        wr2 = wr ** 2 * (1 + 1j * eta)
        me = 1 + mu * wr2 / (wr2 - wi ** 2)
        kk = 1 + 1j * eta
        Am = np.zeros((cells, cells), complex)
        for j in range(cells):
            Am[j, j] = (2 if j < cells - 1 else 1) * kk - wi ** 2 * me
            if j: Am[j, j - 1] = Am[j - 1, j] = -kk
        b = np.zeros(cells, complex); b[0] = kk
        tr[i] = abs(np.linalg.solve(Am, b)[-1])
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.2), sharey=True, layout="constrained")
    for a in ax:
        a.axhspan(lo, hi, color=MINT); a.axhspan(top, 2.6, color="#F3F3F3")
    ax[0].plot(q / np.pi, w)
    ax[0].set(title="Infinite chain", xlabel="Bloch wavenumber / π", ylabel="frequency",
              xlim=(0, 1), ylim=(0, 2.6))
    ax[1].semilogx(np.maximum(tr, 1e-9), w, lw=1.0, color=GREY)
    ax[1].set(title=f"Finite chain, {cells} cells", xlabel="transmission", xlim=(1e-8, 1e2))
    ax[0].text(0.97, (lo + hi) / 2, "resonant gap", va="center", ha="right", color=DEEP, fontsize=9)
    mid = np.argmin(abs(w - (lo + hi) / 2))
    return fig, dict(gap_low=lo, gap_high=hi, t_mid=tr[mid])


# ===================================================== Wave Modelling 4
def bragg(n1=1.45, n2=2.1, periods=12):
    """Quarter-wave stack in air on both sides, normal incidence."""
    nu = np.linspace(0.02, 2, 1600)
    d = np.pi / 2 * nu
    half = np.cos(d) ** 2 - 0.5 * (n1 / n2 + n2 / n1) * np.sin(d) ** 2
    gap = np.abs(half) > 1
    R = np.empty_like(nu); Tt = np.empty_like(nu)
    for i, di in enumerate(d):
        Lm = lambda n: np.array([[np.cos(di), 1j * np.sin(di) / n],
                                 [1j * n * np.sin(di), np.cos(di)]])
        Mm = np.linalg.matrix_power(Lm(n2) @ Lm(n1), periods)
        B, C = Mm @ np.array([1, 1])
        R[i] = abs((B - C) / (B + C)) ** 2
        Tt[i] = 4 / abs(B + C) ** 2
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True, layout="constrained")
    ax[0].plot(nu, half); ax[0].axhline(1, color=LINE, lw=.8); ax[0].axhline(-1, color=LINE, lw=.8)
    ax[0].set(ylabel="half the trace", title="Infinite stack: a gap where |trace/2| > 1")
    ax[1].plot(nu, R, lw=1.1, color=GREY)
    ax[1].set(ylabel="reflectance", xlabel="frequency / design frequency", ylim=(0, 1.02),
              title=f"Finite stack: {periods} periods")
    for a in ax:
        a.fill_between(nu, 0, 1, where=gap, transform=a.get_xaxis_transform(), color=MINT, lw=0)
    return fig, dict(energy=np.abs(R + Tt - 1).max(), Rmax=R[np.argmin(abs(nu - 1))])


def talbot(lam=365.0, p=600.0, duty=0.5):
    """Field behind an amplitude grating, propagating orders only (nm)."""
    kz = lambda m: 2 * np.pi * np.sqrt((1 / lam) ** 2 - (m / p) ** 2)
    M = int(np.floor(p / lam))
    orders = np.arange(-M, M + 1)
    c = duty * np.sinc(orders * duty)
    zT = lam / (1 - np.sqrt(1 - (lam / p) ** 2))
    x = np.linspace(-2 * p, 2 * p, 600)
    z = np.linspace(0, 2 * zT, 500)
    E = sum(cm * np.exp(2j * np.pi * m * x[None] / p) * np.exp(1j * kz(m) * z[:, None])
            for m, cm in zip(orders, c))
    I = np.abs(E) ** 2
    zz = np.arange(400) / 400 * zT
    Ez = sum(cm * np.exp(2j * np.pi * m * x[None] / p) * np.exp(1j * kz(m) * zz[:, None])
             for m, cm in zip(orders, c))
    avg = (np.abs(Ez) ** 2).mean(0)
    c0, c1 = c[M], c[M + 1]
    exact = c0 ** 2 + 4 * c1 ** 2 * np.cos(2 * np.pi * x / p) ** 2
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.0), layout="constrained",
                           gridspec_kw=dict(height_ratios=[2.4, 1]), sharex=True)
    ax[0].imshow(I, origin="lower", aspect="auto", cmap=CMAP,
                 extent=[x[0] / 1e3, x[-1] / 1e3, 0, 2 * zT / 1e3])
    ax[0].axhline(zT / 1e3, color="white", ls=":", lw=1)
    ax[0].set(title="Intensity behind the mask", ylabel="distance (µm)")
    ax[1].plot(x / 1e3, avg, label="average over one Talbot period")
    ax[1].plot(x / 1e3, exact, ls=":", color=WARM, label="formula")
    ax[1].set(xlabel="position (µm)", ylabel="exposure", ylim=(0, None))
    ax[1].legend(loc="lower right", ncols=2)
    return fig, dict(orders=len(orders), talbot_nm=zT, error=np.abs(avg - exact).max())


# ===================================================== Wave Modelling 5
def mask_design(N=96, cutoff=0.085, iters=200):
    """Optimize a mask so that its band-limited image matches a target."""
    f = np.fft.fftfreq(N)
    P = (np.hypot(*np.meshgrid(f, f)) <= cutoff).astype(float)
    blur = lambda a: np.fft.ifft2(P * np.fft.fft2(a)).real
    tgt = np.zeros((N, N))
    tgt[20:76, 24:34] = 1; tgt[66:76, 24:62] = 1; tgt[20:54, 48:58] = 1
    def J(mv):
        a = blur(mv.reshape(N, N)); r = a ** 2 - tgt
        return (r ** 2).sum(), (4 * blur(r * a)).ravel()
    rng = np.random.default_rng(0)
    m0 = 0.1 + 0.8 * rng.random(N * N); dv = rng.standard_normal(N * N); e = 1e-5
    num = (J(m0 + e * dv)[0] - J(m0 - e * dv)[0]) / (2 * e)
    gerr = abs(num - J(m0)[1] @ dv) / abs(num)
    out = minimize(J, 0.1 + 0.8 * tgt.ravel(), jac=True, method="L-BFGS-B",
                   bounds=[(0, 1)] * (N * N), options=dict(maxiter=iters))
    m = out.x.reshape(N, N)
    ims = [tgt, blur(tgt) ** 2, m, blur(m) ** 2]
    names = ["Wanted", "Image of the plain mask", "Optimized mask", "Its image"]
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.3), layout="constrained")
    for a, im, nm in zip(ax, ims, names):
        a.imshow(im, cmap=CMAP, vmin=0, vmax=1.15); a.set_title(nm, fontsize=9)
        a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
        if nm != "Wanted": a.contour(tgt, [0.5], colors=[WARM], linewidths=.7)
    return fig, dict(before=J(tgt.ravel())[0], after=out.fun, grad_error=gerr, unknowns=N * N)


# ===================================================== Wave Modelling 6
def virtual_sensing(N=40, sensors=(10, 20, 30, 40), target=16, used=3, fs=200, T=60.0, seed=8):
    """Four accelerometers on a cantilever; the motion of a point without a sensor
    is estimated from the first modes of the model."""
    rng = np.random.default_rng(seed)
    K, M, _, h = beam_fe(N)
    lam, U = eigh(K, M)
    Phi = U[0::2, :8]                                  # displacement of nodes 1..N in 8 modes
    n = int(T * fs)
    force = rng.standard_normal(n)
    drive = Phi[int(.7 * N) - 1]                       # random push at 70 % of the height
    q = np.empty((8, n))
    for j in range(8):
        w = np.sqrt(lam[j])
        b, a = signal.bilinear([drive[j]], [1, 2 * .02 * w, w * w], fs)
        q[j] = signal.lfilter(b, a, force)
    u = Phi @ q                                        # true motion of every node
    s_idx = np.array(sensors) - 1
    meas = u[s_idx] + .02 * u[s_idx].std(1, keepdims=True) * rng.standard_normal((len(s_idx), n))
    q_hat = np.linalg.pinv(Phi[s_idx, :used]) @ meas
    u_hat = Phi[:, :used] @ q_hat
    err = np.sqrt(np.mean((u_hat[target - 1] - u[target - 1]) ** 2)) / u[target - 1].std()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained",
                           gridspec_kw=dict(width_ratios=[1, 2.2]))
    i = np.argmax(np.abs(u[-1]))
    z = np.arange(1, N + 1) * h
    sc = 0.32 / np.abs(u[:, i]).max()
    ax[0].plot([0, 0], [0, 1], color=LINE, lw=1)
    ax[0].plot(np.r_[0, u[:, i]] * sc, np.r_[0, z], color=LINE, lw=4, label="true")
    ax[0].plot(np.r_[0, u_hat[:, i]] * sc, np.r_[0, z], color=DEEP, lw=1.4, label="estimated")
    ax[0].plot(meas[:, i] * sc, z[s_idx], "o", ms=6, color=DEEP, mfc="white", label="sensors")
    ax[0].plot(u_hat[target - 1, i] * sc, z[target - 1], "s", ms=6, color=WARM, label="no sensor")
    ax[0].fill_between([-.42, .42], -.06, 0, color="#DDDDDD", lw=0)
    ax[0].set(xlim=(-.45, .45), ylim=(-.07, 1.04), title="One instant")
    ax[0].axis("off")
    ax[0].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(-.05, .98))
    tt = np.arange(n) / fs
    w = (tt > 20) & (tt < 26)
    ax[1].plot(tt[w], u[target - 1, w], color=LINE, lw=3, label="true")
    ax[1].plot(tt[w], u_hat[target - 1, w], color=DEEP, lw=1.1, label=f"estimated from {len(s_idx)} sensors, {used} modes")
    ax[1].set(xlabel="time", ylabel="displacement", title="The point without a sensor")
    ax[1].legend(loc="lower left", fontsize=8, ncols=2)
    return fig, dict(error=err, sensors=len(s_idx), modes=used)


def model_updating(N=48, zones=6, damaged=1, factor=.7, modes=6, noise=1e-3, alpha=1e-3, seed=3):
    """A cantilever has lost stiffness in one zone. Locate it from measured frequencies."""
    rng = np.random.default_rng(seed)
    per = N // zones
    true = np.ones(zones); true[damaged] = factor
    K, M, parts, h = beam_fe(N, np.repeat(true, per))
    lam_meas = eigh(K, M, eigvals_only=True)[:modes] * (1 + 2 * noise * rng.standard_normal(modes))
    Kz = [sum(parts[e] for e in range(z * per, (z + 1) * per)) for z in range(zones)]
    theta = np.ones(zones)
    for _ in range(15):
        K, M, _, _ = beam_fe(N, np.repeat(theta, per))
        lam, U = eigh(K, M)
        lam, U = lam[:modes], U[:, :modes]
        r = (lam_meas - lam) / lam_meas
        S = np.array([[U[:, j] @ Kz[z] @ U[:, j] for z in range(zones)] for j in range(modes)]) / lam_meas[:, None]
        theta = theta + np.linalg.solve(S.T @ S + alpha * np.eye(zones), S.T @ r - alpha * (theta - 1))
    fig, ax = plt.subplots(figsize=(7.4, 2.8), layout="constrained")
    xz = np.arange(zones)
    ax.bar(xz, true, width=.7, color="none", edgecolor=LINE, lw=2, label="true")
    ax.bar(xz, theta, width=.4, color=DEEP, label="identified")
    ax.axhline(1, color=LINE, lw=.8, ls=":")
    ax.set_xticks(xz, [f"{z * per * h:.2f}-{(z + 1) * per * h:.2f}" for z in xz])
    ax.set(ylim=(0, 1.2), xlabel="zone (height)", ylabel="stiffness / nominal",
           title=f"Stiffness of six zones from {modes} measured frequencies")
    ax.legend(loc="lower right", ncols=2, fontsize=8.5)
    return fig, dict(found=int(np.argmin(theta)), value=theta.min(), err=np.abs(theta - true).max())


def holography(N=256, seed=3, noise=0.01):
    """Recover a source line from the field measured half a wavelength away."""
    rng = np.random.default_rng(seed)
    lam, d = 1.0, 0.5
    L = 16 * lam
    x = (np.arange(N) - N / 2) * L / N
    v = (np.exp(-((x + 2) / 0.35) ** 2) - 0.8 * np.exp(-((x + .9) / 0.3) ** 2)
         + 0.9 * np.exp(-((x - 2.2) / 0.5) ** 2))
    kx = 2 * np.pi * np.fft.fftfreq(N, L / N); k = 2 * np.pi / lam
    kz = np.sqrt((k ** 2 - kx ** 2).astype(complex))
    H = np.exp(1j * kz * d)
    p = np.fft.ifft(H * np.fft.fft(v))
    sig = noise * np.abs(p).max() / np.sqrt(2)
    p = p + sig * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    P = np.fft.fft(p)
    naive = np.fft.ifft(P / H).real
    target = np.sqrt(2) * sig * np.sqrt(N)
    alphas = np.logspace(-8, 1, 200)
    def sol(a): return np.conj(H) * P / (np.abs(H) ** 2 + a)
    res = np.array([np.linalg.norm(np.fft.ifft(H * sol(a) - P)) for a in alphas])
    a = alphas[np.argmin(abs(res - target))]
    tik = np.fft.ifft(sol(a)).real
    err = np.linalg.norm(tik - v) / np.linalg.norm(v)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True, layout="constrained")
    ax[0].plot(x, naive, lw=.5, color=WARM)
    ax[0].set(title=f"Direct inversion of data with {noise:.0%} noise",
              ylabel="source (arb. scale)")
    ax[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax[1].plot(x, v, color=LINE, lw=3, label="true source")
    ax[1].plot(x, tik, label="regularized")
    ax[1].set(title="Same data, regularized", xlabel="position / wavelength", ylabel="source")
    ax[1].legend(loc="upper right")
    return fig, dict(alpha=a, error=err, blowup=np.abs(naive).max())


def fem_freqs(N, L=2 * np.pi):
    """Frequencies (in units of c/R) of a string of length L with fixed ends, from N linear elements."""
    from scipy.linalg import eigh
    h = L / N
    n = N - 1
    K = (np.diag(2 * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / h
    M = h * (np.diag(4 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / 6
    return np.sqrt(np.sort(eigh(K, M, eigvals_only=True)))


def fem_convergence():
    """Relative error of the first five finite element frequencies of a string, against the size of the elements."""
    sizes = np.array([8, 16, 32, 64, 128, 256])
    exact = np.arange(1, 6) / 2
    err = np.array([np.abs(fem_freqs(N)[:5] - exact) / exact for N in sizes])
    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout="constrained")
    h = 2 * np.pi / sizes
    for k in range(5):
        ax.loglog(h, err[:, k], "o-", ms=4, lw=1.1, color=[DEEP, TEAL, WARM, GREY, INK][k], label=f"mode {k + 1}")
    ax.loglog(h, err[0, 0] * (h / h[0]) ** 2, color=GREY, lw=1, ls=":")
    ax.set(xlabel="size of the elements (in units of R)", ylabel="relative error",
           title="Convergence of the first five modes")
    ax.legend(frameon=False, fontsize=9)
    return fig


def pot_convergence(sizes=(8, 16, 24, 32, 40), nm=4):
    """Mesh convergence of the flowerpot: the first frequencies against the number of elements.

    Left: the frequencies. Right: the change of each frequency with respect to the finest mesh,
    which is the reference of the test (no exact solution is known for this structure).
    """
    from .pot import convergence
    data = convergence(sizes, nm=nm)
    n = np.array([e for e, _ in data], float)
    F = np.array([f for _, f in data])
    ref = F[-1]
    dev = np.abs(F[:-1] - ref) / ref * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained")
    cols = [DEEP, TEAL, WARM, GREY]
    for k in range(nm):
        a1.plot(n, F[:, k], marker="o", ms=3.5, lw=1.2, color=cols[k], label=f"mode {k + 1}")
        a2.plot(n[:-1], dev[:, k], marker="o", ms=3.5, lw=1.2, color=cols[k], label=f"mode {k + 1}")
    a1.set(xscale="log", xlabel="number of elements", ylabel="frequency (Hz)", title="The frequencies")
    a2.set(xscale="log", yscale="log", xlabel="number of elements",
           ylabel="change from the finest mesh (%)", title="Change with respect to the finest mesh")
    a1.legend(frameon=False, fontsize=8)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def tower_bands(ks=1e9, rpm=(8, 14), blades=3):
    """The excitation bands of the rotor (1P and blade passing) against the first two sway frequencies of the tower."""
    from .tower import model, N_ELEM
    r = model(n=N_ELEM, ks=ks, nm=4)
    f1, f2 = r["freq"][0], r["freq"][2]
    lo, hi = rpm[0] / 60, rpm[1] / 60
    fig, ax = plt.subplots(figsize=(7.4, 2.2), layout="constrained")
    ax.axvspan(lo, hi, color=TEAL, alpha=.35, lw=0)
    ax.axvspan(blades * lo, blades * hi, color=WARM, alpha=.35, lw=0)
    ax.text((lo + hi) / 2, 0.93, "1P", ha="center", va="top", color=DEEP, fontsize=9, transform=ax.get_xaxis_transform())
    ax.text((blades * lo + blades * hi) / 2, 0.93, f"{blades}P", ha="center", va="top", color=DEEP, fontsize=9,
            transform=ax.get_xaxis_transform())
    for f, name in [(f1, "first sway mode"), (f2, "second sway mode")]:
        ax.axvline(f, color=INK, lw=1.4)
        left = f < 1
        ax.text(f + (-0.02 if left else 0.02), 0.5, f"{name}\n{f:.2f} Hz", ha="right" if left else "left",
                va="center", color=INK, fontsize=8, transform=ax.get_xaxis_transform())
    ax.set(xlim=(0, 3), ylim=(0, 1), yticks=[], xlabel="frequency (Hz)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    return fig


def string_cover(N=16, n=5, titles=True):
    """The FEM solution of the string (mode n, N linear elements) with the exact solution dashed.

    Left: the closed string (a ring). Right: the string with both ends fixed. Same models as the entry.
    """
    from scipy.linalg import eigh
    h = 2 * np.pi / N
    s = np.arange(N) * h
    # closed string: periodic elements
    K = np.zeros((N, N)); M = np.zeros((N, N))
    for e in range(N):
        i, j = e, (e + 1) % N
        K[i, i] += 1 / h; K[j, j] += 1 / h; K[i, j] -= 1 / h; K[j, i] -= 1 / h
        M[i, i] += h / 3; M[j, j] += h / 3; M[i, j] += h / 6; M[j, i] += h / 6
    lam, V = eigh(K, M)
    ring_u = V[:, 2 * n - 1]
    ring_u = ring_u / np.abs(ring_u).max()
    ring_w = np.sqrt(lam[2 * n - 1])
    # both ends fixed: nodes 0..N, interior unknowns 1..N-1
    m = N - 1
    Kf = np.zeros((m, m)); Mf = np.zeros((m, m))
    for i in range(m):
        Kf[i, i] = 2 / h; Mf[i, i] = 4 * h / 6
        if i + 1 < m:
            Kf[i, i + 1] = Kf[i + 1, i] = -1 / h
            Mf[i, i + 1] = Mf[i + 1, i] = h / 6
    lam2, V2 = eigh(Kf, Mf)
    line_u = np.r_[0, V2[:, n - 1], 0]
    line_u = line_u / np.abs(line_u).max()
    line_w = np.sqrt(lam2[n - 1])
    x = np.linspace(0, 2 * np.pi, 400)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 4.0), dpi=120, layout="constrained")
    # closed: the displacement is drawn as a radial offset of the ring
    R, A = 1.0, 0.22
    th = np.linspace(0, 2 * np.pi, 400)
    a1.plot(R * np.cos(th), R * np.sin(th), color=LINE, lw=1)
    ex = R + A * np.cos(n * th)
    a1.plot(ex * np.cos(th), ex * np.sin(th), color=GREY, ls="--", lw=1.2)
    fe = R + A * np.interp(th, s, ring_u, period=2 * np.pi)
    a1.plot(fe * np.cos(th), fe * np.sin(th), color=DEEP, lw=2.2)
    a1.set(aspect="equal", xticks=[], yticks=[], title=f"closed string: FEM ω = {ring_w:.2f}, exact ω = {n}" if titles else None)
    # fixed ends: the displacement drawn above the string
    a2.plot([0, 2 * np.pi], [0, 0], color=LINE, lw=1)
    a2.plot(x, 0.3 * np.sin(n / 2 * x), color=GREY, ls="--", lw=1.2)
    sg = np.linspace(0, 2 * np.pi, N + 1)
    a2.plot(sg, 0.3 * line_u, color=DEEP, lw=2.2)
    a2.plot(sg, 0 * sg, "o", ms=3, color=TEAL)
    a2.set(ylim=(-0.5, 0.5), xticks=[], yticks=[],
           title=f"fixed ends: FEM ω = {line_w:.2f}, exact ω = {n / 2:.2f}" if titles else None)
    for a in (a1, a2):
        a.spines[:].set_visible(False)
    return fig


def plate_modes(h=0.07):
    """A plate with a hole, meshed with triangles, and its first two modes from the matrices K and M."""
    from matplotlib.tri import Triangulation
    from scipy.spatial import Delaunay
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh
    from collections import Counter
    xs, ys = np.meshgrid(np.arange(0, 2 + h / 2, h), np.arange(0, 1 + h / 2, h))
    P = np.c_[xs.ravel(), ys.ravel()]
    P = P[np.hypot(P[:, 0] - 1, P[:, 1] - 0.5) > 0.25]          # no nodes inside the hole
    tri = Delaunay(P).simplices
    cen = P[tri].mean(axis=1)
    T = tri[np.hypot(cen[:, 0] - 1, cen[:, 1] - 0.5) > 0.25]
    edges = Counter(tuple(sorted(e)) for t in T for e in [(t[0], t[1]), (t[1], t[2]), (t[0], t[2])])
    bnd = np.unique([i for e, c in edges.items() if c == 1 for i in e])
    free = np.setdiff1d(np.arange(len(P)), bnd)
    idx = -np.ones(len(P), int)
    idx[free] = np.arange(len(free))
    I, J, Kv, Mv = [], [], [], []
    for t in T:
        B = np.c_[np.ones(3), P[t]]
        area = abs(np.linalg.det(B)) / 2
        G = np.linalg.solve(B, np.eye(3))[1:]
        Ke = area * G.T @ G
        Me = area / 12 * (np.ones((3, 3)) + np.eye(3))
        for a in range(3):
            for b in range(3):
                if idx[t[a]] >= 0 and idx[t[b]] >= 0:
                    I.append(idx[t[a]]); J.append(idx[t[b]]); Kv.append(Ke[a, b]); Mv.append(Me[a, b])
    n = len(free)
    K = coo_matrix((Kv, (I, J)), shape=(n, n)).tocsc()
    M = coo_matrix((Mv, (I, J)), shape=(n, n)).tocsc()
    vals, vecs = eigsh(K, k=4, M=M, sigma=0, which="LM")
    order = np.argsort(vals)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), layout="constrained")
    tr = Triangulation(P[:, 0], P[:, 1], T)
    axes[0].triplot(tr, lw=.35, color=TEAL)
    axes[0].set(aspect="equal", title="The mesh", xticks=[], yticks=[])
    for i, (k, ax) in enumerate(zip(order[:2], axes[1:])):
        u = np.zeros(len(P))
        u[free] = vecs[:, k]
        ax.tripcolor(tr, u, shading="gouraud", cmap=CMAP)
        ax.triplot(tr, lw=.2, color="#FFFFFF", alpha=.5)
        ax.set(aspect="equal", xticks=[], yticks=[], title=f"mode {i + 1}: ωL/c = {np.sqrt(vals[k]):.2f}")
    return fig


# Card pictures: one function per entry, in the order of the series.
ALL = {"sa1": machine_room, "sa2": beyond_spectrogram, "sa3": floor_path,
       "wm1": column_modes, "wm2": panel_duct, "wm3": resonant_chain, "wm4": bragg,
       "wm5": mask_design, "wm6": virtual_sensing}


def sample_segments(load=1, seg_index=5):
    """One segment of 0.34 s of each condition, at one load: its spectrum, with triangles at
    the defect frequencies of the rule and their harmonics, and a legend for the colours."""
    from wavelib import cwru
    from matplotlib.lines import Line2D
    marks = {"BPFO": ("outer race (BPFO)", WARM), "BPFI": ("inner race (BPFI)", TEAL),
             "BSF": ("ball (BSF)", GREY)}
    fr = cwru.SHAFT_HZ[load]
    rpm = round(60 * fr)
    fig = plt.figure(figsize=(7.4, 5.4), layout="constrained")
    subs = fig.subfigures(2, 2)
    data = []
    for cl in cwru.CLASSES:
        seg = cwru.segments(cwru.record(cwru.FILES[cl][load]))[seg_index]
        data.append((cl, cwru.amplitude_spectrum(seg)))
    ymax = max(A[(f > 2) & (f <= 400)].max() for _, (f, A) in data) * 1.12   # one scale for all four
    for sf, (cl, (f, A)) in zip(subs.ravel(), data):
        ax = sf.subplots(1, 1)
        m = (f > 2) & (f <= 400)
        ax.plot(f[m], A[m], lw=.9, color=DEEP)
        ax.fill_between(f[m], 0, A[m], color=TEAL, alpha=.3, lw=0)
        top = ymax / 1.12 * 1.12
        for key, (name, col) in marks.items():
            for k in cwru.HARMONICS[key]:
                ax.plot([k * cwru.FAULT_ORDERS[key] * fr], [top], "v", color=col, ms=5, ls="none")
        ax.set(xlim=(0, 400), ylim=(0, ymax * 1.1), xlabel="frequency (Hz)", ylabel="amplitude",
               title=f"{cl}, {load} hp ({fr:.2f} Hz)")
    handles = [Line2D([], [], marker="v", ls="none", color=col, ms=6, label=name)
               for name, col in marks.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig


def _cwru_envelope(cl, load, seg_index):
    """Band chosen by kurtosis for recording cl at this load; the filtered segment seg_index
    and the magnitude of its analytic signal (the envelope), without removing the mean."""
    from wavelib import cwru
    n = cwru.FILES[cl][load]
    x = cwru.record(n)
    fc, bw = cwru.best_band(n)
    sos = signal.butter(4, [fc - bw / 2, fc + bw / 2], btype="band", fs=cwru.FS, output="sos")
    y = signal.sosfiltfilt(sos, x)
    e = np.abs(signal.hilbert(y))
    sl = slice(seg_index * cwru.HOP, seg_index * cwru.HOP + cwru.SEG)
    return fc, bw, y[sl], e[sl]


def envelope_segments(load=1, seg_index=5, width=0.04):
    """A fragment of `width` seconds of the segment of sample_segments, one per condition, centred
    on the largest peak of the envelope: the filtered signal (orange) and its envelope (dark green,
    with its mirror image dotted). The four fragments share one scale."""
    from wavelib import cwru
    W = int(round(width * cwru.FS))
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharey=True, layout="constrained")
    data = []
    for cl in cwru.CLASSES:
        fc, bw, y, e = _cwru_envelope(cl, load, seg_index)
        a = min(max(int(np.argmax(e)) - W // 2, 0), y.size - W)
        data.append((cl, fc, bw, y[a:a + W], e[a:a + W]))
    ymax = 1.1 * max(max(np.abs(y).max(), e.max()) for _, _, _, y, e in data)
    for ax, (cl, fc, bw, y, e) in zip(axes.ravel(), data):
        t = np.arange(W) / cwru.FS * 1e3
        ax.plot(t, y, lw=.6, color=WARM)
        ax.plot(t, e, lw=1.2, color=DEEP)
        ax.plot(t, -e, ":", lw=1.2, color=DEEP)
        ax.set(ylim=(-ymax, ymax), xlabel="time (ms)", ylabel="amplitude",
               title=f"{cl}: band {fc:.0f} Hz, {bw:.0f} Hz wide")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=WARM, lw=.6, label="filtered signal"),
               Line2D([], [], color=DEEP, lw=1.2, label="envelope"),
               Line2D([], [], color=DEEP, lw=1.2, ls=":", label="envelope, mirror image")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig


def envelope_spectra(load=1, seg_index=5):
    """The envelope of the same four segments, as spectra, with triangles at the defect
    frequencies of the rule and their harmonics, as in sample_segments."""
    from wavelib import cwru
    from matplotlib.lines import Line2D
    marks = {"BPFO": ("outer race (BPFO)", WARM), "BPFI": ("inner race (BPFI)", TEAL),
             "BSF": ("ball (BSF)", GREY)}
    fr = cwru.SHAFT_HZ[load]
    fig = plt.figure(figsize=(7.4, 5.4), layout="constrained")
    subs = fig.subfigures(2, 2)
    data = []
    for cl in cwru.CLASSES:
        _, _, _, e = _cwru_envelope(cl, load, seg_index)
        data.append((cl, cwru.amplitude_spectrum(e - e.mean())))
    ymax = max(A[(f > 2) & (f <= 400)].max() for _, (f, A) in data) * 1.12   # one scale for all four
    for sf, (cl, (f, A)) in zip(subs.ravel(), data):
        ax = sf.subplots(1, 1)
        m = (f > 2) & (f <= 400)
        ax.plot(f[m], A[m], lw=.9, color=DEEP)
        ax.fill_between(f[m], 0, A[m], color=TEAL, alpha=.3, lw=0)
        for key, (name, col) in marks.items():
            for k in cwru.HARMONICS[key]:
                ax.plot([k * cwru.FAULT_ORDERS[key] * fr], [ymax], "v", color=col, ms=5, ls="none")
        ax.set(xlim=(0, 400), ylim=(0, ymax * 1.1), xlabel="frequency (Hz)", ylabel="amplitude",
               title=f"{cl}, {load} hp ({fr:.2f} Hz)")
    handles = [Line2D([], [], marker="v", ls="none", color=col, ms=6, label=name)
               for name, col in marks.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig


def confusion_pair(spec_cm, env_cm):
    """Confusion matrices of the line rule on the spectrum and of the envelope rule. Rows: true
    class; columns: predicted class; each row is the share of its true class."""
    from wavelib import cwru
    heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", MINT, TEAL, DEEP])   # palette only
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), layout="constrained")
    for ax, cm, title in zip(axes, (spec_cm, env_cm), ("Line rule on the spectrum", "Line rule on the envelope")):
        R = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(R, cmap=heat, vmin=0, vmax=1)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                ax.text(j, i, f"{R[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if R[i, j] > .6 else INK)
        ax.set_xticks(range(len(cwru.CLASSES)))
        ax.set_xticklabels(cwru.CLASSES, rotation=25, ha="right")
        ax.set_yticks(range(len(cwru.CLASSES)))
        ax.set_yticklabels(cwru.CLASSES)
        ax.set(xlabel="predicted", ylabel="true", title=title)
    return fig


def beyond_spectrum():
    """Spectrum of the whole simulated record: top, low frequencies; bottom, all frequencies
    up to 8 kHz on a logarithmic amplitude scale (the bump near 3.1 kHz is the bearing)."""
    t, x, fp, ratio, fs = plant_recording()
    f, A = amplitude_spectrum(x, fs)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.0), layout="constrained")
    m = f <= 140
    ax[0].plot(f[m], A[m], lw=.9, color=DEEP)
    ax[0].set(xlim=(0, 140), xlabel="frequency (Hz)", ylabel="amplitude", title="Low frequencies")
    ax[1].semilogy(f[1:] / 1e3, A[1:], lw=.6, color=TEAL)
    ax[1].set(xlim=(0, fs / 2e3), xlabel="frequency (kHz)", ylabel="amplitude", title="All frequencies, logarithmic scale")
    return fig


def beyond_spectrogram_only():
    """The spectrogram of the simulated record, as a heatmap (time against frequency)."""
    t, x, fp, ratio, fs = plant_recording()
    xd, fsd = signal.resample_poly(x, 1, 16), fs / 16
    fs_, tt, S = signal.spectrogram(xd, fsd, nperseg=1024, noverlap=960)
    fig, ax = plt.subplots(figsize=(7.4, 3.0), layout="constrained")
    heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", MINT, TEAL, DEEP])   # palette only
    ax.pcolormesh(tt, fs_, np.log10(S + 1e-9), cmap=heat, shading="auto",
                  rasterized=True, vmin=np.log10(S.max()) - 4)
    ax.set(ylim=(0, 140), xlabel="time (s)", ylabel="frequency (Hz)",
           title="Spectrogram: the pump runs up, then stays")
    return fig


def beyond_filter_top():
    """Top: spectrum of the last three seconds (log scale); middle: a quarter of a second."""
    t, x, fp, ratio, fs = plant_recording()
    steady = t >= 5
    f, A = amplitude_spectrum(x[steady], fs)
    m = (t >= 6) & (t < 6.25)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.0), layout="constrained")
    ax[0].semilogy(f[1:] / 1e3, A[1:], lw=.6, color=GREY)
    ax[0].axvspan(2.3, 3.9, color=MINT)
    ax[0].set(xlim=(0, 8), ylim=(1e-6, 1), xlabel="frequency (kHz)", ylabel="amplitude",
              title="Spectrum: tones below 200 Hz, a faint bump around 3 kHz (shaded band)")
    ax[1].plot((t[m] - 6) * 1e3, x[m], lw=.6, color=GREY)
    ax[1].set(xlabel="time (ms)", ylabel="pressure", title="The recording: only the slow tones are visible")
    return fig


def beyond_filter_bottom():
    """The same quarter of a second after the band-pass filter (2.3 to 3.9 kHz)."""
    t, x, fp, ratio, fs = plant_recording()
    sos = signal.butter(4, (2300, 3900), btype="bandpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x)
    m = (t >= 6) & (t < 6.25)
    fig, ax = plt.subplots(figsize=(7.4, 2.2), layout="constrained")
    ax.plot((t[m] - 6) * 1e3, xf[m], lw=.6, color=DEEP)
    ax.set(xlabel="time (ms)", ylabel="pressure", title="After a band-pass filter: regular clicks")
    return fig


def beyond_windows():
    """Two spectrograms of the same 300 ms of the steady part: a long window and a short one."""
    t, x, fp, ratio, fs = plant_recording()
    t0, t1 = 5.5, 5.8
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.0), sharex=True, layout="constrained")
    for a, n, name in ((ax[0], 4096, "Long window (256 ms): sharp tones, smeared clicks"),
                       (ax[1], 128, "Short window (8 ms): separate clicks, the tones are gone")):
        f, tt, S = signal.spectrogram(x, fs, nperseg=n, noverlap=n - 32)
        k = (tt >= t0) & (tt <= t1)
        g = f >= 12
        L = np.log10(S[np.ix_(g, k)] + 1e-12)
        a.pcolormesh((tt[k] - t0) * 1e3, f[g], L, cmap=CMAP.reversed(), shading="auto",
                     rasterized=True, vmin=L.max() - 5, vmax=L.max())
        a.set(yscale="log", ylim=(15, 6000), ylabel="frequency (Hz)", title=name)
    ax[1].set(xlabel="time (ms)")
    return fig


def beyond_scalogram(w0=6.0):
    """The scalogram (Morlet wavelet transform) of the same 300 ms, last three seconds of the record."""
    t, x, fp, ratio, fs = plant_recording()
    t0, t1 = 5.5, 5.8
    fig, ax = plt.subplots(figsize=(7.4, 3.2), layout="constrained")
    i0, i1 = int((t0 - .2) * fs), int((t1 + .2) * fs)
    freqs = np.geomspace(15, 6000, 90)
    W = np.abs(morlet_cwt(x[i0:i1], fs, freqs, w0))
    keep = slice(int(.2 * fs), int(.2 * fs) + int((t1 - t0) * fs), 8)
    L = np.log10(W[:, keep] + 1e-6)
    tw = np.arange(W.shape[1])[keep] / fs - .2
    ax.pcolormesh(tw * 1e3, freqs, L, cmap=CMAP.reversed(), shading="auto", rasterized=True,
                  vmin=L.max() - 2.5, vmax=L.max())
    ax.set(yscale="log", ylim=(15, 6000), ylabel="frequency (Hz)", xlabel="time (ms)",
           title="Scalogram: a window for each frequency, both are visible")
    return fig, dict(df_long=fs / 4096, df_short=fs / 128, df_wavelet_25=25 / w0,
                     dt_wavelet_3100=w0 / (2 * np.pi * 3100) * 1e3)


def beyond_morlet(w0=6.0):
    """The Morlet wavelet at two frequencies: its width is 6 / (2 pi f) in each case."""
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.4), layout="constrained")
    for a, f, half in ((ax[0], 25.0, .15), (ax[1], 3100.0, .0015)):
        sig = w0 / (2 * np.pi * f)
        tau = np.linspace(-half, half, 4000)
        env = np.exp(-tau**2 / (2 * sig**2))
        psi = np.exp(2j * np.pi * f * tau) * env
        a.plot(tau * 1e3, psi.real, color=DEEP, lw=.9)
        a.plot(tau * 1e3, env, color=WARM, ls=":", lw=1)
        a.plot(tau * 1e3, -env, color=WARM, ls=":", lw=1)
        a.set(xlabel="time (ms)", ylabel="value",
              title=f"Morlet wavelet at {f:g} Hz: width of about {sig * 1e3:.1f} ms (dotted: envelope)")
    return fig


def beyond_order_tracking():
    """The run-up: speed, and the samples per shaft turn with fixed-time sampling against order tracking."""
    t, x, fp, ratio, fs = plant_recording()
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True, layout="constrained")
    ax[0].plot(t, fp, color=DEEP, lw=1.2)
    ax[0].set(ylabel="shaft speed (Hz)", title="The speed changes during the run-up")
    ax[1].plot(t, fs / fp, color=GREY, lw=1.2, label="fixed time sampling")
    ax[1].axhline(64, color=WARM, lw=1.4, label="after order tracking")
    ax[1].set(xlabel="time (s)", ylabel="samples per turn", ylim=(0, 1200))
    ax[1].legend(loc="center right")
    return fig
