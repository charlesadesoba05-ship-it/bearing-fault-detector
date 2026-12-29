"""Turn raw vibration into a feature table.

Each recording is cut into overlapping windows. For every window we compute:

* time-domain statistics (RMS, kurtosis, crest factor, ...), which react to
  impacts in general;
* envelope-spectrum amplitudes at the bearing defect frequencies, which say
  *where* the impacts come from (outer race, inner race or ball).

Envelope analysis: band-pass the signal around the structural resonance that
the impacts excite, take the Hilbert envelope, then the spectrum of that
envelope. A race defect shows up as a peak at its defect frequency.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy.stats import kurtosis, skew

from .bearings import BearingGeometry

TIME_FEATURES = [
    "rms",
    "std",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
]
DEFECTS = ["ftf", "bpfo", "bpfi", "bsf2"]
ENVELOPE_FEATURES = [f"env_{name}_h{h}" for name in DEFECTS for h in (1, 2, 3)] + ["env_shaft"]
N_BANDS = 8
BAND_FEATURES = [f"band_{i}" for i in range(N_BANDS)]
FEATURE_NAMES = TIME_FEATURES + ENVELOPE_FEATURES + BAND_FEATURES


def windows(x: np.ndarray, size: int = 4096, step: int = 2048) -> np.ndarray:
    """Split a 1-D signal into overlapping windows, shape (n_windows, size)."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size < size:
        raise ValueError(f"signal has {x.size} samples, need at least {size}")
    n = 1 + (x.size - size) // step
    idx = np.arange(size)[None, :] + step * np.arange(n)[:, None]
    return x[idx]


def time_features(w: np.ndarray) -> np.ndarray:
    w = w - w.mean()
    absw = np.abs(w)
    rms = np.sqrt(np.mean(w**2))
    peak = absw.max()
    mean_abs = absw.mean()
    return np.array(
        [
            rms,
            w.std(),
            peak,
            w.max() - w.min(),
            peak / rms,
            kurtosis(w, fisher=False),
            skew(w),
            rms / mean_abs,
            peak / mean_abs,
            peak / np.mean(np.sqrt(absw)) ** 2,
        ]
    )


def envelope_spectrum(
    w: np.ndarray, fs: float, band: tuple[float, float] = (2000.0, 5000.0), nfft: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Frequency axis (Hz) and amplitude of the envelope spectrum of one window."""
    nyq = fs / 2
    low, high = band[0] / nyq, min(band[1], 0.95 * nyq) / nyq
    sos = sps.butter(4, [low, high], btype="bandpass", output="sos")
    filtered = sps.sosfiltfilt(sos, w - w.mean())
    env = np.abs(sps.hilbert(filtered))
    env = (env - env.mean()) * np.hanning(env.size)
    nfft = nfft or 4 * env.size
    spec = np.abs(np.fft.rfft(env, n=nfft)) * 2 / env.size
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    return freqs, spec


def _peak_near(freqs: np.ndarray, spec: np.ndarray, target: float, tol: float) -> float:
    mask = (freqs >= target * (1 - tol)) & (freqs <= target * (1 + tol))
    return float(spec[mask].max()) if mask.any() else 0.0


def envelope_features(
    w: np.ndarray, fs: float, rpm: float, bearing: BearingGeometry, band: tuple[float, float] = (2000.0, 5000.0)
) -> np.ndarray:
    """Envelope-spectrum peaks at each defect frequency and its 2nd and 3rd harmonics.

    Peaks are divided by the median of the envelope spectrum below 500 Hz, so the
    features measure how much a peak stands out rather than overall vibration level.
    """
    freqs, spec = envelope_spectrum(w, fs, band)
    baseline = np.median(spec[(freqs > 5) & (freqs < 500)]) + 1e-12
    f = bearing.defect_frequencies(rpm)
    out = []
    for name in DEFECTS:
        for h in (1, 2, 3):
            out.append(_peak_near(freqs, spec, h * f[name], tol=0.03) / baseline)
    out.append(_peak_near(freqs, spec, f["shaft"], tol=0.03) / baseline)
    return np.log1p(np.array(out))


def band_features(w: np.ndarray, fs: float) -> np.ndarray:
    """Share of spectral energy in N_BANDS equal bands from 0 to fs/2."""
    power = np.abs(np.fft.rfft((w - w.mean()) * np.hanning(w.size))) ** 2
    edges = np.linspace(0, power.size, N_BANDS + 1).astype(int)
    energy = np.array([power[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
    return energy / (energy.sum() + 1e-12)


def extract_features(
    x: np.ndarray,
    fs: float,
    rpm: float,
    bearing: BearingGeometry,
    *,
    window: int = 4096,
    step: int = 2048,
    band: tuple[float, float] = (2000.0, 5000.0),
) -> np.ndarray:
    """Feature matrix for one recording, shape (n_windows, len(FEATURE_NAMES))."""
    rows = []
    for w in windows(x, window, step):
        rows.append(np.concatenate([time_features(w), envelope_features(w, fs, rpm, bearing, band), band_features(w, fs)]))
    return np.vstack(rows)
