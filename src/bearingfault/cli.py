"""Command line: download data, train and evaluate, predict on new recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import scipy.io as sio

from . import cwru, plots
from .bearings import CWRU_DRIVE_END
from .features import FEATURE_NAMES, extract_features
from .model import build_dataset, class_order, envelope_rule, evaluate, train
from .synthetic import synthetic_dataset

FS = cwru.TARGET_FS


def _recordings(source: str, data_dir: Path, seed: int, seconds: float = 5.0):
    """Yield (fault, size_label, load_hp, rpm, signal)."""
    if source == "cwru":
        missing = [r.filename for r in cwru.CATALOGUE if not (data_dir / r.filename).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} CWRU files missing in {data_dir} (e.g. {missing[0]}). "
                             f"Run: bearingfault download --data-dir {data_dir}")
        for rec in cwru.CATALOGUE:
            x, rpm = cwru.load_recording(rec, data_dir)
            yield rec.fault, rec.size_label, rec.load_hp, rpm, x
    else:
        for kind, sev, load, rpm, x in synthetic_dataset(CWRU_DRIVE_END, seed=seed, duration=seconds):
            yield kind, kind if kind == "normal" else f"{kind}_{sev:.3f}", load, rpm, x


def cmd_download(args) -> None:
    paths = cwru.download(args.data_dir)
    print(f"{len(paths)} files ready in {args.data_dir}")


def cmd_train(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = list(_recordings(args.source, Path(args.data_dir), args.seed, args.synthetic_seconds))
    print(f"{len(recs)} recordings, extracting features ...")
    df = build_dataset(recs, FS, CWRU_DRIVE_END, window=args.window, step=args.window // 2)
    df.to_csv(out / "features.csv", index=False)
    target = "fault" if args.target == "type" else "size_label"

    results = {}
    splits = ("load", "size", "random") if target == "fault" else ("load", "random")
    for split in splits:
        ev = evaluate(df, target=target, split=split, seed=args.seed)
        results[split] = ev.as_dict()
        print(f"\n[{split} split] window accuracy {ev.accuracy:.3f}, macro F1 {ev.macro_f1:.3f}, "
              f"recording accuracy (majority vote) {ev.recording_accuracy:.3f}")
        for name, acc in zip(ev.fold_names, ev.fold_accuracy):
            print(f"  {name}: {acc:.3f}")
        if split in ("load", "size"):
            title = {"load": "leave-one-load-out", "size": "leave-one-fault-size-out"}[split]
            plots.confusion(ev.confusion, ev.classes, str(out / f"confusion_{split}.png"),
                            f"{args.source.upper()}: {title} ({ev.n_windows} windows)")
    rule = envelope_rule(df) if target == "fault" else None
    if rule is not None:
        print("\nEnvelope-analysis rule (no training), accuracy on faulty windows:")
        print(rule.round(3).to_string())
        results["envelope_rule"] = rule.round(4).to_dict()
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    model = train(df, target=target, seed=args.seed)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "fs": FS, "window": args.window,
                 "target": target, "classes": class_order(df[target])}, out / "model.joblib")
    plots.importance(model, str(out / "feature_importance.png"))
    examples = {}
    for fault, _, load, rpm, x in recs:
        if load == 0 and fault not in examples:
            examples[fault] = (x, rpm)
    plots.envelope_spectra({k: examples[k] for k in ("normal", "inner", "ball", "outer") if k in examples},
                           FS, CWRU_DRIVE_END, str(out / "envelope_spectra.png"))
    _write_report(out, args.source, target, results, len(recs), len(df), rule)
    print(f"\nSaved report, figures and model to {out}/")


def _write_report(out: Path, source: str, target: str, results: dict, n_recs: int, n_windows: int, rule=None) -> None:
    names = {"load": "Leave-one-load-out (unseen recordings)",
             "size": "Leave-one-fault-size-out (unseen bearings)",
             "random": "Random window split (leaky, for comparison)"}
    lines = [
        f"# Results: {source.upper()} data, target = {target}",
        "",
        f"{n_recs} recordings, {n_windows} windows of 4096 samples (0.34 s at 12 kHz), 50% overlap.",
        "",
        "| Evaluation | Window accuracy | Macro F1 | Recording accuracy (majority vote) |",
        "|---|---:|---:|---:|",
    ]
    for split, r in results.items():
        if split not in names:
            continue
        lines.append(f"| {names[split]} | {r['window_accuracy']:.3f} | {r['macro_f1']:.3f} | {r['recording_accuracy']:.3f} |")
    for split in ("load", "size"):
        if split in results:
            lines += ["", f"{names[split]}, per fold:", ""]
            lines += [f"- {name}: {acc:.3f}" for name, acc in results[split]["folds"].items()]
    if rule is not None:
        lines += ["", "Envelope-analysis rule (no training), accuracy on faulty windows:", "",
                  "| Fault | " + " | ".join(f"size {c}" if c[0].isdigit() else c for c in rule.columns) + " |",
                  "|---|" + "---:|" * len(rule.columns)]
        for idx, row in rule.iterrows():
            lines.append(f"| {idx} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")


def _read_signal(path: Path) -> np.ndarray:
    if path.suffix == ".mat":
        mat = sio.loadmat(path)
        keys = sorted(k for k in mat if k.endswith("_DE_time"))
        if not keys:
            raise SystemExit(f"no *_DE_time variable in {path}")
        return np.ravel(mat[keys[-1]]).astype(float)
    if path.suffix == ".npy":
        return np.load(path).ravel().astype(float)
    return np.loadtxt(path, delimiter=",").ravel().astype(float)


def cmd_predict(args) -> None:
    bundle = joblib.load(args.model)
    x = _read_signal(Path(args.file))
    if args.fs != bundle["fs"]:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(args.fs), int(bundle["fs"]))
        x = resample_poly(x, int(bundle["fs"]) // g, int(args.fs) // g)
    feats = extract_features(x, bundle["fs"], args.rpm, CWRU_DRIVE_END, window=bundle["window"], step=bundle["window"] // 2)
    pred = bundle["model"].predict(feats)
    labels, counts = np.unique(pred, return_counts=True)
    print(f"{len(pred)} windows")
    for label, count in sorted(zip(labels, counts), key=lambda t: -t[1]):
        print(f"  {label:<14}{count:>5}  ({count / len(pred):.0%})")
    print(f"Diagnosis: {labels[np.argmax(counts)]}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bearingfault", description="Bearing fault classification from vibration data")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download the CWRU files used for training")
    d.add_argument("--data-dir", default="data/cwru")
    d.set_defaults(func=cmd_download)

    t = sub.add_parser("train", help="extract features, cross-validate, save model and report")
    t.add_argument("--source", choices=["cwru", "synthetic"], default="cwru")
    t.add_argument("--data-dir", default="data/cwru")
    t.add_argument("--target", choices=["type", "size"], default="type",
                   help="type: normal/inner/ball/outer; size: also split faults by diameter (10 classes)")
    t.add_argument("--window", type=int, default=4096)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--synthetic-seconds", type=float, default=5.0, help="length of each simulated recording")
    t.add_argument("--out", default=None, help="output folder (default results/<source>)")
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("predict", help="diagnose one recording with a saved model")
    r.add_argument("--model", required=True)
    r.add_argument("--file", required=True, help=".mat (uses *_DE_time), .npy or .csv")
    r.add_argument("--fs", type=float, default=12_000)
    r.add_argument("--rpm", type=float, required=True)
    r.set_defaults(func=cmd_predict)

    args = p.parse_args(argv)
    if getattr(args, "out", "x") is None:
        args.out = f"results/{args.source}" + ("" if args.target == "type" else "_size")
    args.func(args)


if __name__ == "__main__":
    main()
