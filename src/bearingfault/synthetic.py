"""Synthetic bearing vibration for tests and a quick demo.

Uses the standard impulse model (McFadden and Smith, 1984): each time a ball
rolls over a defect it strikes it, and the strike rings the housing at a
structural resonance. So a fault signal is a train of decaying sine bursts
repeating at the defect frequency, on top of shaft-rate vibration and noise.

* Outer race (fixed): bursts at BPFO, constant strength.
* Inner race (turns with the shaft): bursts at BPFI, strength modulated at
  shaft speed as the defect moves in and out of the load zone.
* Ball: bursts at 2*BSF, modulated at the cage frequency (FTF).

A small random jitter on each impact time stands in for ball slip.
This is a teaching model, not a substitute for test-rig data.
"""

from __future__ import annotations

import numpy as np

from .bearings import BearingGeometry

CLASSES = ("normal", "inner", "ball", "outer")


def simulate(
    kind: str,
    bearing: BearingGeometry,
    *,
    rpm: float = 1797.0,
    fs: float = 12_000.0,
    duration: float = 5.0,
    severity: float = 1.0,
    noise: float = 0.15,
    resonance_hz: float = 3400.0,
    seed: int | None = None,
) -> np.ndarray:
    """Simulated drive-end acceleration (arbitrary units) for one recording."""
    if kind not in CLASSES:
        raise ValueError(f"kind must be one of {CLASSES}")
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    fr = rpm / 60.0

    x = 0.08 * np.sin(2 * np.pi * fr * t + rng.uniform(0, 2 * np.pi))
    x += 0.04 * np.sin(2 * np.pi * 2 * fr * t + rng.uniform(0, 2 * np.pi))
    x += noise * rng.standard_normal(n)

    if kind == "normal":
        return x

    if kind == "outer":
        rate, mod = bearing.bpfo(fr), np.ones(n)
    elif kind == "inner":
        rate = bearing.bpfi(fr)
        mod = 0.6 + 0.4 * np.cos(2 * np.pi * fr * t + rng.uniform(0, 2 * np.pi))
    else:
        rate = 2 * bearing.bsf(fr)
        mod = 0.6 + 0.4 * np.cos(2 * np.pi * bearing.ftf(fr) * t + rng.uniform(0, 2 * np.pi))
        severity *= 0.7  # ball faults are usually weaker

    # One decaying burst at the resonance.
    tb = np.arange(int(0.006 * fs)) / fs
    burst = np.exp(-900.0 * tb) * np.sin(2 * np.pi * resonance_hz * tb)

    period = 1.0 / rate
    times = np.arange(rng.uniform(0, period), duration, period)
    times = times + rng.normal(0, 0.01 * period, times.size)  # slip
    impulses = np.zeros(n)
    idx = np.clip((times * fs).astype(int), 0, n - 1)
    np.add.at(impulses, idx, severity * rng.uniform(0.8, 1.2, idx.size))
    x += np.convolve(impulses * mod, burst)[:n]
    return x


def synthetic_dataset(
    bearing: BearingGeometry,
    *,
    loads_rpm: dict[int, float] | None = None,
    severities: tuple[float, ...] = (0.6, 1.0, 1.6),
    duration: float = 5.0,
    seed: int = 0,
):
    """Yield (label, severity, load_hp, rpm, signal) for every class, load and severity.

    Severity plays the role of fault size: each severity is a different
    simulated "bearing", so the size split can be tried on synthetic data too.
    """
    loads_rpm = loads_rpm or {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}
    rng = np.random.default_rng(seed)
    for load, rpm in loads_rpm.items():
        for kind in CLASSES:
            for sev in severities if kind != "normal" else (1.0,):
                yield kind, sev, load, rpm, simulate(
                    kind,
                    bearing,
                    rpm=rpm,
                    duration=duration,
                    severity=sev,
                    noise=rng.uniform(0.1, 0.25),
                    resonance_hz=rng.uniform(3000, 3800),
                    seed=int(rng.integers(1 << 31)),
                )
