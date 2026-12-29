# Bearing Fault Detector

[![tests](https://github.com/charlesadesoba05-ship-it/bearing-fault-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/charlesadesoba05-ship-it/bearing-fault-detector/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Classifies rolling-element bearing faults (**normal, inner race, ball, outer race**) from vibration data. It uses envelope analysis to build features, a scikit-learn random forest to classify them, and an evaluation designed so the scores aren't flattered by data leakage.

The model is trained and tested on the public [Case Western Reserve University (CWRU) bearing dataset](https://engineering.case.edu/bearingdatacenter).

![Envelope spectra](results/cwru/envelope_spectra.png)

*Each fault type leaves its mark at a different frequency in the envelope spectrum: the inner race at BPFI (with shaft-speed sidebands) and the outer race at BPFO and its harmonics. The normal bearing shows only the 120 Hz electrical line.*

## Results

40 recordings (normal plus inner race, ball and outer race faults of 0.007, 0.014 and 0.021 in, each at 0–3 hp), cut into 2,291 windows of 0.34 s.

| How the data is split | Window accuracy | Macro F1 | Recording accuracy |
|---|---:|---:|---:|
| **Leave one motor load out** (test recordings never seen) | 0.999 | 0.999 | 1.000 |
| **Leave one fault size out** (test bearings never seen) | 0.604 | 0.682 | 0.590 |
| Random window split (leaky, shown for comparison) | 1.000 | 1.000 | 1.000 |

Recording accuracy is a majority vote over all windows of a recording. Full numbers: [`results/cwru/report.md`](results/cwru/report.md).

### What the numbers mean

- **Random splits overstate performance.** Neighbouring windows of one recording are nearly identical. If some go to training and some to testing, the test is mostly memory. Many published CWRU results use this split.
- **Holding out a motor load is better, but still generous.** CWRU ran each damaged bearing at all four loads, so the "unseen" recordings come from bearings the model has already seen. This gives 99.9%.
- **Holding out a fault size is the honest test.** Each fault size is a different physical bearing, so this split asks whether the model can diagnose a bearing it has never met. Accuracy drops to 60%, mostly because ball faults and some outer race faults get confused (see the confusion matrix below).
- **A physics rule with no training does about as well.** Picking whichever defect frequency (BPFO, BPFI or 2×BSF) stands out most in the envelope spectrum gets 66% of faulty windows right. It is very reliable for inner race faults (94%) and weak for ball faults (29%).

| Envelope rule, accuracy on faulty windows | 0.007 in | 0.014 in | 0.021 in | All sizes |
|---|---:|---:|---:|---:|
| Inner race | 1.00 | 0.83 | 1.00 | 0.94 |
| Ball | 0.11 | 0.69 | 0.07 | 0.29 |
| Outer race | 1.00 | 0.24 | 1.00 | 0.75 |

This matches the CWRU benchmark study by Smith and Randall (2015). They found inner race faults easy to diagnose, ball faults often hard, and some 0.014 in recordings not to show the expected fault signature. The takeaway for real plant data: before trusting a high accuracy figure, check that it holds on machines or bearings the model has never seen.

| Leave one load out | Leave one fault size out |
|---|---|
| ![](results/cwru/confusion_load.png) | ![](results/cwru/confusion_size.png) |

## Method

**Data.** Drive-end accelerometer, 12 kHz drive-end fault experiments plus normal baseline (file list in [`cwru.py`](src/bearingfault/cwru.py)). Two quirks in the raw files are handled:

- The normal baseline recordings are sampled at **48 kHz**, not 12 kHz. Reading them as 12 kHz puts every frequency in the wrong place. Here they are resampled to 12 kHz. You can check this: the fan-end spectrum of the normal files only matches the other recordings when read at 48 kHz.
- `99.mat` also contains file 98's variables, and `98.mat` has no RPM value. Variables are picked by file number, with nominal speed as the fallback.

**Features** (31 per window of 4,096 samples, 50% overlap):

- *Time domain:* RMS, standard deviation, peak, peak-to-peak, crest factor, kurtosis, skewness, shape, impulse and clearance factors.
- *Envelope spectrum:* band-pass 2–5 kHz (where the impacts ring the structure), Hilbert envelope, FFT. Peak height at FTF, BPFO, BPFI and 2×BSF (1st to 3rd harmonics) and shaft speed, each divided by the spectrum's median level. The defect frequencies are worked out from the bearing geometry (SKF 6205: 9 balls, d = 7.94 mm, D = 39.04 mm) and the measured speed of each recording.
- *Spectral shape:* share of energy in 8 frequency bands.

**Model.** Standard scaler plus a random forest (400 trees, balanced class weights).

**Evaluation.** Leave-one-group-out cross-validation by motor load and by fault size, plus the random split for contrast, and the training-free envelope rule as a baseline.

## Quick start

```bash
git clone https://github.com/charlesadesoba05-ship-it/bearing-fault-detector.git
cd bearing-fault-detector
pip install -e ".[dev]"

bearingfault download                 # 40 .mat files (about 135 MB) into data/cwru
bearingfault train                    # features, cross-validation, figures, model -> results/cwru
bearingfault train --target size      # 10 classes: fault type and diameter
bearingfault predict --model results/cwru/model.joblib --file data/cwru/130.mat --rpm 1797
```

No download needed for a quick look. This runs the whole pipeline on simulated signals (impact model of McFadden and Smith):

```bash
bearingfault train --source synthetic
```

Python:

```python
from bearingfault import CWRU_DRIVE_END, extract_features
X = extract_features(signal, fs=12_000, rpm=1797, bearing=CWRU_DRIVE_END)  # (n_windows, 31)
```

## Project layout

```
src/bearingfault/
  bearings.py    defect frequencies from bearing geometry
  cwru.py        dataset catalogue, download, loading (resampling, file quirks)
  features.py    windowing, time features, envelope spectrum, band energies
  model.py       dataset assembly, random forest, leakage-safe evaluation, envelope rule
  synthetic.py   simulated fault signals for tests and the demo
  plots.py       confusion matrices, envelope spectra, feature importance
  cli.py         download / train / predict
tests/           13 tests: kinematics vs CWRU's published values, features, loader quirks, model, CLI
```

## Tests

```bash
pytest -q
```

CI runs on synthetic data only, so it never hits the CWRU servers.

## References

- CWRU Bearing Data Center, Case Western Reserve University. https://engineering.case.edu/bearingdatacenter
- W.A. Smith, R.B. Randall, "Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study", *Mechanical Systems and Signal Processing*, 64–65 (2015) 100–131.
- P.D. McFadden, J.D. Smith, "Model for the vibration produced by a single point defect in a rolling element bearing", *Journal of Sound and Vibration*, 96(1) (1984) 69–82.

## License

MIT for the code. The CWRU data is not included in this repository. It is downloaded from the CWRU Bearing Data Center.
