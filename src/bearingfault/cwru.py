"""Case Western Reserve University (CWRU) bearing dataset: catalogue, download, loading.

Source: CWRU Bearing Data Center, https://engineering.case.edu/bearingdatacenter

We use the drive-end accelerometer (``*_DE_time``) from the 12 kHz drive-end
fault experiments plus the normal baseline recordings:

* 4 motor loads: 0, 1, 2, 3 hp (about 1797, 1772, 1750, 1730 rpm)
* 3 fault types: inner race, ball, outer race (centred at 6:00)
* 3 fault diameters: 0.007, 0.014, 0.021 in

Two things in the raw files that trip people up:

1. The normal baseline files are sampled at 48 kHz, not 12 kHz. Using them as
   12 kHz puts every frequency in the wrong place. We resample them to 12 kHz.
2. File 99.mat also contains the variables of file 98, and 98.mat has no RPM
   variable. We pick variables by file number and fall back to nominal speed.
"""

from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly

BASE_URL = "https://engineering.case.edu/sites/default/files/{file_id}.mat"
NOMINAL_RPM = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}
TARGET_FS = 12_000


@dataclass(frozen=True)
class Recording:
    file_id: int
    fault: str  # normal | inner | ball | outer
    size_in: float | None  # fault diameter in inches (None for normal)
    load_hp: int
    fs: int  # sampling rate of the file as published

    @property
    def size_label(self) -> str:
        return "normal" if self.fault == "normal" else f"{self.fault}_{self.size_in:.3f}"

    @property
    def filename(self) -> str:
        return f"{self.file_id}.mat"


def _catalogue() -> list[Recording]:
    recs = [Recording(97 + load, "normal", None, load, 48_000) for load in range(4)]
    first_ids = {
        ("inner", 0.007): 105, ("ball", 0.007): 118, ("outer", 0.007): 130,
        ("inner", 0.014): 169, ("ball", 0.014): 185, ("outer", 0.014): 197,
        ("inner", 0.021): 209, ("ball", 0.021): 222, ("outer", 0.021): 234,
    }  # fmt: skip
    for (fault, size), first in first_ids.items():
        recs += [Recording(first + load, fault, size, load, 12_000) for load in range(4)]
    return recs


CATALOGUE: list[Recording] = _catalogue()


def download(data_dir: str | Path, recordings: list[Recording] | None = None, *, retries: int = 3, verbose: bool = True) -> list[Path]:
    """Download the catalogue files into ``data_dir`` (skips files already there)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for rec in recordings or CATALOGUE:
        path = data_dir / rec.filename
        if path.exists() and path.stat().st_size > 0:
            paths.append(path)
            continue
        url = BASE_URL.format(file_id=rec.file_id)
        for attempt in range(1, retries + 1):
            try:
                if verbose:
                    print(f"downloading {url}")
                tmp = path.with_suffix(".part")
                with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
                    fh.write(resp.read())
                sio.loadmat(tmp)  # make sure it is a real .mat file
                tmp.replace(path)
                break
            except Exception as exc:  # network errors, HTML error pages, ...
                if attempt == retries:
                    raise RuntimeError(
                        f"could not download {url}: {exc}. Download it by hand from "
                        "https://engineering.case.edu/bearingdatacenter and save it as "
                        f"{path}"
                    ) from exc
                time.sleep(2 * attempt)
        paths.append(path)
    return paths


def load_recording(rec: Recording, data_dir: str | Path, target_fs: int = TARGET_FS) -> tuple[np.ndarray, float]:
    """Drive-end signal resampled to ``target_fs``, and the shaft speed in rpm."""
    mat = sio.loadmat(Path(data_dir) / rec.filename)
    prefix = f"X{rec.file_id:03d}"
    key = f"{prefix}_DE_time"
    if key not in mat:
        candidates = sorted(k for k in mat if k.endswith("_DE_time"))
        if not candidates:
            raise KeyError(f"{rec.filename} has no drive-end signal")
        key = candidates[-1]
    x = np.asarray(mat[key], dtype=float).ravel()
    rpm_key = f"{prefix}RPM"
    rpm = float(np.ravel(mat[rpm_key])[0]) if rpm_key in mat else NOMINAL_RPM[rec.load_hp]
    if rec.fs != target_fs:
        g = math.gcd(rec.fs, target_fs)
        x = resample_poly(x, target_fs // g, rec.fs // g)
    return x, rpm
