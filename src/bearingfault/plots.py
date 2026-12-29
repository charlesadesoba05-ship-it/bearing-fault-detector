"""Figures for the report."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .bearings import BearingGeometry  # noqa: E402
from .features import FEATURE_NAMES, envelope_spectrum  # noqa: E402

DEFECT_STYLE = {"bpfo": ("BPFO", "#dc2626"), "bpfi": ("BPFI", "#2563eb"), "bsf2": ("2×BSF", "#059669")}


def confusion(cm: np.ndarray, classes: list[str], path: str, title: str) -> None:
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    size = 1.0 + 0.75 * len(classes)
    fig, ax = plt.subplots(figsize=(size + 1.2, size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                    color="white" if cm_norm[i, j] > 0.6 else "#111827")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def envelope_spectra(examples: dict[str, tuple[np.ndarray, float]], fs: float, bearing: BearingGeometry, path: str,
                     window: int = 4096, max_hz: float = 500.0) -> None:
    """One envelope spectrum per class with the defect frequencies marked."""
    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 2.1 * len(examples)), sharex=True)
    for ax, (name, (x, rpm)) in zip(np.atleast_1d(axes), examples.items()):
        f, s = envelope_spectrum(x[:window], fs)
        keep = f <= max_hz
        ax.plot(f[keep], s[keep], color="#111827", linewidth=1)
        defects = bearing.defect_frequencies(rpm)
        for key, (label, color) in DEFECT_STYLE.items():
            for h in (1, 2, 3):
                ax.axvline(h * defects[key], color=color, alpha=0.6 if h == 1 else 0.25, linestyle="--", linewidth=1,
                           label=label if h == 1 else None)
        ax.set_ylabel(name)
        ax.set_yticks([])
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].set_title("Envelope spectrum of one 0.34 s window per class (dashed: defect frequency and harmonics)")
    axes[-1].set_xlabel("Frequency [Hz]")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def importance(model, path: str, top: int = 15) -> None:
    forest = model.named_steps["forest"]
    order = np.argsort(forest.feature_importances_)[::-1][:top]
    fig, ax = plt.subplots(figsize=(7, 0.32 * top + 1))
    ax.barh([FEATURE_NAMES[i] for i in order][::-1], forest.feature_importances_[order][::-1], color="#2563eb")
    ax.set_xlabel("Random forest importance (mean impurity decrease)")
    ax.set_title(f"Top {top} features")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
