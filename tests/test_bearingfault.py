import numpy as np
import pytest
import scipy.io as sio

from bearingfault import cwru
from bearingfault.bearings import CWRU_DRIVE_END as B
from bearingfault.cli import main
from bearingfault.features import (
    FEATURE_NAMES,
    envelope_spectrum,
    extract_features,
    time_features,
    windows,
)
from bearingfault.model import build_dataset, envelope_rule, evaluate
from bearingfault.synthetic import simulate, synthetic_dataset

FS = 12_000


# --- bearing kinematics -----------------------------------------------------

def test_defect_frequencies_match_cwru_published_multipliers():
    # CWRU lists these as multiples of shaft speed for the drive-end SKF 6205.
    assert B.bpfi(1.0) == pytest.approx(5.4152, abs=2e-4)
    assert B.bpfo(1.0) == pytest.approx(3.5848, abs=2e-4)
    assert B.ftf(1.0) == pytest.approx(0.39828, abs=1e-4)
    assert 2 * B.bsf(1.0) == pytest.approx(4.7135, abs=2e-4)


# --- features ---------------------------------------------------------------

def test_windows_shape_and_overlap():
    w = windows(np.arange(10_000), size=4096, step=2048)
    assert w.shape == (3, 4096)
    assert w[1, 0] == 2048
    with pytest.raises(ValueError):
        windows(np.arange(100), size=4096)


def test_time_features_of_a_sine():
    t = np.arange(48_000) / FS
    f = dict(zip(FEATURE_NAMES, time_features(np.sin(2 * np.pi * 50 * t))))
    assert f["rms"] == pytest.approx(1 / np.sqrt(2), rel=1e-3)
    assert f["crest_factor"] == pytest.approx(np.sqrt(2), rel=1e-3)
    assert f["kurtosis"] == pytest.approx(1.5, rel=1e-2)


@pytest.mark.parametrize("kind,defect", [("outer", "bpfo"), ("inner", "bpfi"), ("ball", "bsf2")])
def test_envelope_spectrum_peaks_at_the_defect_frequency(kind, defect):
    rpm = 1772.0
    x = simulate(kind, B, rpm=rpm, duration=2.0, seed=3)
    f, s = envelope_spectrum(x[:8192], FS)
    band = (f > 50) & (f < 250)
    peak = f[band][np.argmax(s[band])]
    assert peak == pytest.approx(B.defect_frequencies(rpm)[defect], rel=0.03)


def test_feature_matrix_has_no_nans():
    X = extract_features(simulate("inner", B, duration=2.0, seed=1), FS, 1797, B)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert np.isfinite(X).all()


# --- CWRU loader ------------------------------------------------------------

def test_catalogue_is_complete():
    assert len(cwru.CATALOGUE) == 40
    assert len({r.file_id for r in cwru.CATALOGUE}) == 40
    for fault in ("inner", "ball", "outer"):
        for size in (0.007, 0.014, 0.021):
            loads = sorted(r.load_hp for r in cwru.CATALOGUE if r.fault == fault and r.size_in == size)
            assert loads == [0, 1, 2, 3]
    assert all(r.fs == 48_000 for r in cwru.CATALOGUE if r.fault == "normal")


def test_loader_handles_file_quirks(tmp_path):
    rng = np.random.default_rng(0)
    # 99.mat carries file 98's variables too and has no RPM entry.
    sio.savemat(tmp_path / "99.mat", {
        "X098_DE_time": rng.standard_normal((4000, 1)),
        "X099_DE_time": np.ones((48_000, 1)),
    })
    rec = next(r for r in cwru.CATALOGUE if r.file_id == 99)
    x, rpm = cwru.load_recording(rec, tmp_path)
    assert rpm == cwru.NOMINAL_RPM[2]
    assert x.size == 12_000  # 48 kHz resampled to 12 kHz
    assert np.allclose(x[100:-100], 1.0, atol=1e-6)

    sio.savemat(tmp_path / "105.mat", {"X105_DE_time": np.zeros((5000, 1)), "X105RPM": np.array([[1797]])})
    x, rpm = cwru.load_recording(next(r for r in cwru.CATALOGUE if r.file_id == 105), tmp_path)
    assert (x.size, rpm) == (5000, 1797.0)


# --- model ------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_df():
    recs = [(k, k if k == "normal" else f"{k}_{s:.3f}", load, rpm, x)
            for k, s, load, rpm, x in synthetic_dataset(B, duration=1.5, seed=0)]
    return build_dataset(recs, FS, B)


def test_classifier_on_unseen_loads(synthetic_df):
    ev = evaluate(synthetic_df, split="load")
    assert ev.accuracy > 0.85
    assert ev.classes == ["normal", "inner", "ball", "outer"]
    assert ev.confusion.sum() == ev.n_windows


def test_size_split_holds_out_whole_bearings(synthetic_df):
    ev = evaluate(synthetic_df, split="size")
    assert len(ev.fold_accuracy) == 3
    assert ev.n_windows < len(synthetic_df)  # 3 hp normal always trains
    with pytest.raises(ValueError):
        evaluate(synthetic_df, target="size_label", split="size")


def test_envelope_rule_table(synthetic_df):
    table = envelope_rule(synthetic_df)
    assert list(table.index) == ["inner", "ball", "outer", "all types"]
    assert table.loc["all types", "all sizes"] > 0.9


def test_cli_train_and_predict(tmp_path, capsys):
    out = tmp_path / "run"
    main(["train", "--source", "synthetic", "--synthetic-seconds", "1.5", "--out", str(out)])
    for name in ("report.md", "metrics.json", "model.joblib", "confusion_load.png", "envelope_spectra.png"):
        assert (out / name).exists()
    np.save(tmp_path / "sig.npy", simulate("outer", B, rpm=1750, duration=2.0, seed=42))
    main(["predict", "--model", str(out / "model.joblib"), "--file", str(tmp_path / "sig.npy"), "--rpm", "1750"])
    assert "Diagnosis: outer" in capsys.readouterr().out
