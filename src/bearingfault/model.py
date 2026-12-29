"""Dataset assembly, model, and leakage-safe evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .bearings import BearingGeometry
from .features import FEATURE_NAMES, extract_features

TYPE_ORDER = ["normal", "inner", "ball", "outer"]


def build_dataset(
    recordings: Iterable[tuple[str, str, int, float, np.ndarray]],
    fs: float,
    bearing: BearingGeometry,
    *,
    window: int = 4096,
    step: int = 2048,
) -> pd.DataFrame:
    """Feature table with one row per window.

    ``recordings`` yields (fault_type, size_label, load_hp, rpm, signal).
    """
    frames = []
    for rec_id, (fault, size_label, load, rpm, x) in enumerate(recordings):
        feats = extract_features(x, fs, rpm, bearing, window=window, step=step)
        df = pd.DataFrame(feats, columns=FEATURE_NAMES)
        df["fault"] = fault
        df["size_label"] = size_label
        df["load_hp"] = load
        df["recording"] = rec_id
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def make_model(seed: int = 0) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=400, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed
                ),
            ),
        ]
    )


@dataclass
class Evaluation:
    split: str
    target: str
    classes: list[str]
    fold_names: list[str]
    fold_accuracy: list[float]
    accuracy: float
    macro_f1: float
    recording_accuracy: float  # majority vote over each test recording's windows
    confusion: np.ndarray
    n_windows: int
    n_recordings: int

    def as_dict(self) -> dict:
        return {
            "split": self.split,
            "target": self.target,
            "classes": self.classes,
            "folds": dict(zip(self.fold_names, self.fold_accuracy)),
            "window_accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "recording_accuracy": self.recording_accuracy,
            "confusion_matrix": self.confusion.tolist(),
            "n_windows": self.n_windows,
            "n_recordings": self.n_recordings,
        }


def class_order(labels: Iterable[str]) -> list[str]:
    labels = sorted(set(labels))
    return sorted(labels, key=lambda s: (TYPE_ORDER.index(s.split("_")[0]), s))


def evaluate(df: pd.DataFrame, *, target: str = "fault", split: str = "load", seed: int = 0) -> Evaluation:
    """Cross-validated accuracy.

    split="load": train on three motor loads, test on the fourth, for each load in
    turn. Every test window comes from recordings the model has never seen.
    split="size": train on two fault diameters, test on the third. CWRU ran each
    damaged bearing at all four loads, so a load split still tests the same
    physical bearings. A size split tests bearings the model has never seen.
    Normal recordings at 0, 1 and 2 hp are held out one per fold (3 hp always
    trains). Only valid for target="fault".
    split="random": shuffle windows into 5 folds. Neighbouring windows of the same
    recording land in train and test, so this score is optimistic; it is kept only
    to show the size of that effect.
    """
    X = df[FEATURE_NAMES].to_numpy()
    y = df[target].to_numpy()
    classes = class_order(y)
    if split == "load":
        folds = list(LeaveOneGroupOut().split(X, y, groups=df["load_hp"]))
        names = [f"test on {int(df['load_hp'].iloc[test[0]])} hp" for _, test in folds]
    elif split == "size":
        if target != "fault":
            raise ValueError("the size split only makes sense for target='fault'")
        sizes = sorted(s for s in df["size_label"].str.split("_").str[1].dropna().unique())
        if len(sizes) < 2:
            raise ValueError("the size split needs at least two fault sizes")
        group = np.full(len(df), -1)
        for i, size in enumerate(sizes):
            group[df["size_label"].str.endswith(size).to_numpy()] = i
        normal = (df["fault"] == "normal").to_numpy()
        group[normal] = np.where(df["load_hp"].to_numpy()[normal] < len(sizes), df["load_hp"].to_numpy()[normal], -1)
        folds = [(np.flatnonzero(group != g), np.flatnonzero(group == g)) for g in range(len(sizes))]
        names = [f"test on size {s} faults" for s in sizes]
    elif split == "random":
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
        names = [f"fold {i + 1}" for i in range(len(folds))]
    else:
        raise ValueError("split must be 'load', 'size' or 'random'")

    pred = np.full(len(y), None, dtype=object)
    fold_acc = []
    for train, test in folds:
        model = make_model(seed).fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        fold_acc.append(accuracy_score(y[test], pred[test]))

    tested = pred != None  # noqa: E711  (size split never tests 3 hp normal)
    y, pred = y[tested], pred[tested].astype(y.dtype)
    votes = pd.DataFrame({"rec": df["recording"].to_numpy()[tested], "true": y, "pred": pred})
    majority = votes.groupby("rec").agg(true=("true", "first"), pred=("pred", lambda s: s.value_counts().idxmax()))
    return Evaluation(
        split=split,
        target=target,
        classes=classes,
        fold_names=names,
        fold_accuracy=fold_acc,
        accuracy=accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
        recording_accuracy=float((majority["true"] == majority["pred"]).mean()),
        confusion=confusion_matrix(y, pred, labels=classes),
        n_windows=int(tested.sum()),
        n_recordings=int(votes["rec"].nunique()),
    )


def envelope_rule(df: pd.DataFrame) -> pd.DataFrame:
    """Physics-only baseline on faulty windows: pick the defect frequency
    (BPFO, BPFI or 2xBSF) whose envelope peaks (1st-3rd harmonic) stand out most.

    Needs no training data, so it is a fair reference for how well the
    classifier generalises. Returns accuracy per fault type and size.
    """
    faulty = df[df["fault"] != "normal"].copy()
    scores = pd.DataFrame({
        "outer": faulty[[f"env_bpfo_h{h}" for h in (1, 2, 3)]].sum(axis=1),
        "inner": faulty[[f"env_bpfi_h{h}" for h in (1, 2, 3)]].sum(axis=1),
        "ball": faulty[[f"env_bsf2_h{h}" for h in (1, 2, 3)]].sum(axis=1),
    })
    faulty["correct"] = scores.idxmax(axis=1) == faulty["fault"]
    faulty["size"] = faulty["size_label"].str.split("_").str[1]
    table = faulty.pivot_table(index="fault", columns="size", values="correct", aggfunc="mean")
    table["all sizes"] = faulty.groupby("fault")["correct"].mean()
    table.loc["all types"] = list(faulty.groupby("size")["correct"].mean()) + [faulty["correct"].mean()]
    return table.reindex(["inner", "ball", "outer", "all types"])


def train(df: pd.DataFrame, *, target: str = "fault", seed: int = 0) -> Pipeline:
    return make_model(seed).fit(df[FEATURE_NAMES].to_numpy(), df[target].to_numpy())
