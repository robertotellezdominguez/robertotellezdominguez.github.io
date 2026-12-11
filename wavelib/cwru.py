"""Bearing recordings of the Case Western Reserve University (CWRU) Bearing Data Center.

Drive-end accelerometer, 12 kHz, deep-groove ball bearing SKF 6205-2RS, 9 balls.
Four conditions, each recorded at four motor loads (0 to 3 horsepower); the fault
diameter is 0.007 inch in every faulty recording. Each file is one recording of one
bearing under one load: a held-out load is therefore a new recording, not a new
segment of a known one.

The files are downloaded once into data/cwru (a folder that git does not track).
"""
from functools import lru_cache
from pathlib import Path
import urllib.request

import numpy as np
from scipy import signal, stats
from scipy.io import loadmat

FS = 12_000                                   # samples per second
ROOT = Path(__file__).resolve().parent.parent / "data" / "cwru"
URL = "https://engineering.case.edu/sites/default/files/{n}.mat"

# file numbers of the Data Center, by condition and load (hp)
FILES = {
    "healthy":    {0: 97,  1: 98,  2: 99,  3: 100},
    "inner race": {0: 105, 1: 106, 2: 107, 3: 108},
    "ball":       {0: 118, 1: 119, 2: 120, 3: 121},
    "outer race": {0: 130, 1: 131, 2: 132, 3: 133},
}
CLASSES = list(FILES)
# the largest faults (fault diameter 0.021 inch): inner race, ball and outer race at @6
FILES_LARGE = {
    "healthy":    FILES["healthy"],
    "inner race": {0: 209, 1: 210, 2: 211, 3: 212},
    "ball":       {0: 222, 1: 223, 2: 224, 3: 225},
    "outer race": {0: 234, 1: 235, 2: 236, 3: 237},
}
# nominal shaft speed of each load, in hertz (1797, 1772, 1750, 1730 rpm)
SHAFT_HZ = {0: 1797 / 60, 1: 1772 / 60, 2: 1750 / 60, 3: 1730 / 60}
# defect frequencies per turn of the shaft, from the Data Center's bearing table
FAULT_ORDERS = {"BPFO": 3.5848, "BPFI": 5.4152, "BSF": 2.3569, "FTF": 0.3983}
HARMONICS = {"BPFO": (1, 2, 3), "BPFI": (1, 2, 3), "BSF": (1, 2), "FTF": (1,)}
SEG, HOP = 4096, 2048                         # about 0.34 s, half overlap
ENV_SEG, ENV_HOP = 12_000, 6_000              # one second, half overlap (envelope spectra)


def balanced(true, pred, classes=CLASSES):
    """Balanced accuracy: the mean over the classes of the share of each class that is found.
    Chance is one quarter whatever the mix of recordings; the plain share of right answers is not."""
    return float(np.mean([(pred[true == c] == c).mean() for c in classes if (true == c).any()]))


def path(n):
    return ROOT / f"{n}.mat"


def fetch(n):
    """The file of recording n, downloaded the first time it is needed."""
    p = path(n)
    if not p.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(n=n), p)
    return p


@lru_cache(maxsize=None)
def record(n):
    """Drive-end acceleration of recording n (one-dimensional array)."""
    m = loadmat(fetch(n))
    key = next(k for k in m if k.endswith("_DE_time"))
    return np.asarray(m[key], float).ravel()


def add_noise(x, a, rng):
    """White noise with a standard deviation a times that of the recording."""
    return x + a * np.std(x) * rng.standard_normal(x.size)


def segments(x, length=SEG, hop=HOP):
    return np.lib.stride_tricks.sliding_window_view(x, length)[::hop]


def amplitude_spectrum(seg, fs=FS):
    """One-sided amplitude spectrum with a Hann window: a tone of amplitude A reads A."""
    w = signal.windows.hann(seg.size, sym=False)
    f = np.fft.rfftfreq(seg.size, 1 / fs)
    return f, 2 * np.abs(np.fft.rfft(seg * w)) / w.sum()


def _peak(f, A, freq):
    """Largest amplitude within the resolution of the spectrum and a 2 % tolerance
    around freq: a bearing does not run at exactly its nominal speed."""
    df = f[1] - f[0]
    tol = max(1.5 * df, 0.02 * freq)
    m = np.abs(f - freq) <= tol
    return A[m].max() if m.any() else 0.0


def local_snr(f, A, freq, skip=20.0, half=150.0):
    """Log10 of the peak at freq against the median of the spectrum within `half` hertz
    of it (the immediate neighbourhood, within `skip`, is left out). 0 means the line
    is as high as its surroundings; 1 means ten times."""
    near = np.abs(f - freq)
    loc = (near <= half) & (near > skip)
    return np.log10(_peak(f, A, freq) / (np.median(A[loc]) + 1e-12) + 1e-3)


# ---- case study 2: the program knows the speed and the bearing ---------------

FAMILIES = {"outer race": "BPFO", "inner race": "BPFI", "ball": "BSF"}
THRESHOLD = 0.7        # chosen on the same recordings by trying a few values; see the case study


def known_scores(seg, load):
    """For each family of defect lines: the mean local SNR of its orders at the nominal speed."""
    f, A = amplitude_spectrum(seg)
    fr = SHAFT_HZ[load]
    return {cls: float(np.mean([local_snr(f, A, k * FAULT_ORDERS[name] * fr)
                                for k in HARMONICS[name]]))
            for cls, name in FAMILIES.items()}


def program(seg, load, threshold=THRESHOLD):
    """The rule: the family whose lines stand out most, or healthy if none stands out."""
    s = known_scores(seg, load)
    best = max(s, key=s.get)
    return best if s[best] > threshold else "healthy"


def run_program(noise=0.0, seed=0, threshold=THRESHOLD):
    """Accuracy of the rule for each load, and its confusion matrix. Nothing is trained."""
    from sklearn.metrics import confusion_matrix
    rng = np.random.default_rng(seed)
    true, pred, load_of = [], [], []
    for cl in CLASSES:
        for load, n in FILES[cl].items():
            x = add_noise(record(n), noise, rng) if noise else record(n)
            for seg in segments(x):
                true.append(cl)
                pred.append(program(seg, load, threshold))
                load_of.append(load)
    true, pred, load_of = np.asarray(true), np.asarray(pred), np.asarray(load_of)
    accs = np.array([balanced(true[load_of == l], pred[load_of == l]) for l in range(4)])
    return accs, confusion_matrix(true, pred, labels=CLASSES)


# ---- case study 3: speed and orders are not given -----------------------------

SPEED_RANGE = (25.0, 32.0)                    # the only prior: the speed range of the rig
ORDERS = np.round(np.arange(0.2, 6.0001, 0.02), 4)


def estimate_speed(x):
    """Shaft speed of a whole recording: its strongest line within SPEED_RANGE."""
    w = signal.windows.hann(x.size, sym=False)
    f = np.fft.rfftfreq(x.size, 1 / FS)
    A = np.abs(np.fft.rfft(x * w))
    m = (f >= SPEED_RANGE[0]) & (f <= SPEED_RANGE[1])
    return f[m][np.argmax(A[m])]


def speed_errors():
    """Estimated speed against the nominal speed of each recording, in hertz."""
    return {(cl, load): (estimate_speed(record(n)), SHAFT_HZ[load])
            for cl in CLASSES for load, n in FILES[cl].items()}


def order_row(seg, speed):
    """Local SNR of the spectrum of seg at every candidate order of the speed."""
    f, A = amplitude_spectrum(seg)
    return np.array([local_snr(f, A, r * speed) for r in ORDERS])


def order_dataset(noise=0.0, seed=0):
    """Order features of every segment; the speed is estimated from its own recording."""
    rng = np.random.default_rng(seed)
    rows, y, L = [], [], []
    for cl in CLASSES:
        for load, n in FILES[cl].items():
            x = add_noise(record(n), noise, rng) if noise else record(n)
            sp = estimate_speed(x)
            for seg in segments(x):
                rows.append(order_row(seg, sp))
                y.append(cl)
                L.append(load)
    return np.asarray(rows), np.asarray(y), np.asarray(L)


def plain_row(seg, bins=60):
    """The plain spectrum, with no physics: 60 bins from 0 to 1 kHz, scaled to sum to one
    (so that the loudness of the recording is removed)."""
    f, A = amplitude_spectrum(seg)
    edges = np.linspace(0, 1000, bins + 1)
    v = np.array([A[(f >= a) & (f < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    return np.log10(v / v.sum() + 1e-9)


def plain_dataset(noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, y, L = [], [], []
    for cl in CLASSES:
        for load, n in FILES[cl].items():
            x = add_noise(record(n), noise, rng) if noise else record(n)
            for seg in segments(x):
                rows.append(plain_row(seg))
                y.append(cl)
                L.append(load)
    return np.asarray(rows), np.asarray(y), np.asarray(L)


def model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(300, random_state=0, class_weight="balanced")


def leave_one_load_out(X, y, L):
    """Train on three loads, test on the fourth, for each load in turn. Returns the
    accuracy for each held-out load, the confusion matrix of all the held-out
    predictions (rows: true class, columns: predicted), and the mean importance of
    each feature over the four trainings."""
    from sklearn.metrics import confusion_matrix
    accs, true_all, pred_all, imp = [], [], [], []
    for held in sorted(set(L)):
        tr, te = L != held, L == held
        m = model().fit(X[tr], y[tr])
        p = m.predict(X[te])
        accs.append(balanced(y[te], p))
        imp.append(m.feature_importances_)
        true_all += list(y[te])
        pred_all += list(p)
    return np.asarray(accs), confusion_matrix(true_all, pred_all, labels=CLASSES), np.mean(imp, 0)


# ---- case studies 5 and 6: envelope of a band ----------------------------------

CENTRES = np.arange(1500, 4751, 250)     # every band lies between 0 and the Nyquist frequency
WIDTHS = (500, 1000, 2000)
BANDS = [(fc, bw) for bw in WIDTHS for fc in CENTRES]
ENV_ORDERS = np.round(np.arange(0.2, 6.0001, 0.05), 4)


def band_kurtosis_map(x):
    """Kurtosis of the band-passed signal for each band: large where impacts ring.
    A simple version of the kurtogram: the band with the largest value is the one
    where the defect's impacts stand out most from the noise."""
    K = np.zeros((len(WIDTHS), len(CENTRES)))
    for i, bw in enumerate(WIDTHS):
        for j, fc in enumerate(CENTRES):
            sos = signal.butter(4, [fc - bw / 2, fc + bw / 2], btype="band", fs=FS, output="sos")
            K[i, j] = stats.kurtosis(signal.sosfiltfilt(sos, x))
    return K


@lru_cache(maxsize=None)
def best_band(n):
    """Centre and width of the band chosen for recording n, using no labels."""
    K = band_kurtosis_map(record(n))
    i, j = np.unravel_index(np.argmax(K), K.shape)
    return CENTRES[j], WIDTHS[i]


def envelope(x, fc, bw):
    sos = signal.butter(4, [fc - bw / 2, fc + bw / 2], btype="band", fs=FS, output="sos")
    e = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
    return e - e.mean()


def envelope_row(e_seg, speed):
    """Local SNR of the envelope spectrum of one segment at the candidate orders."""
    f, A = amplitude_spectrum(e_seg)
    return np.array([local_snr(f, A, r * speed) for r in ENV_ORDERS])


def known_envelope_scores(e_seg, load):
    f, A = amplitude_spectrum(e_seg)
    fr = SHAFT_HZ[load]
    return {cls: float(np.mean([local_snr(f, A, k * FAULT_ORDERS[name] * fr)
                                for k in HARMONICS[name]]))
            for cls, name in FAMILIES.items()}


def run_envelope_program(noise=0.0, seed=0, threshold=THRESHOLD):
    """Known speed and orders, band chosen by kurtosis, fixed rule on the envelope spectrum."""
    from sklearn.metrics import confusion_matrix
    rng = np.random.default_rng(seed)
    true, pred, load_of = [], [], []
    for cl in CLASSES:
        for load, n in FILES[cl].items():
            x = add_noise(record(n), noise, rng) if noise else record(n)
            fc, bw = best_band(n)
            e = envelope(x, fc, bw)
            for seg in segments(e, ENV_SEG, ENV_HOP):
                s = known_envelope_scores(seg, load)
                best = max(s, key=s.get)
                true.append(cl)
                pred.append(best if s[best] > threshold else "healthy")
                load_of.append(load)
    true, pred, load_of = np.asarray(true), np.asarray(pred), np.asarray(load_of)
    accs = np.array([balanced(true[load_of == l], pred[load_of == l]) for l in range(4)])
    return accs, confusion_matrix(true, pred, labels=CLASSES)


def envelope_dataset(noise=0.0, seed=0):
    """Envelope features in every band of BANDS, the speed estimated from each recording.
    The learner is given all bands and chooses among them."""
    rng = np.random.default_rng(seed)
    rows, y, L = [], [], []
    for cl in CLASSES:
        for load, n in FILES[cl].items():
            x = add_noise(record(n), noise, rng) if noise else record(n)
            sp = estimate_speed(x)
            per_band = [segments(envelope(x, fc, bw), ENV_SEG, ENV_HOP) for fc, bw in BANDS]
            for i in range(per_band[0].shape[0]):
                rows.append(np.concatenate([envelope_row(eb[i], sp) for eb in per_band]))
                y.append(cl)
                L.append(load)
    return np.asarray(rows), np.asarray(y), np.asarray(L)
