"""Generate exploratory, diagnostic, and evaluation PNG charts in reports/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, learning_curve

from ml.prep import PROJECT_ROOT, RANDOM_STATE, load_and_split_digits, scale_pixels
from ml.train import METRICS_PATH, MODEL_PATH, predict_from_proba

REPORTS_DIR = PROJECT_ROOT / "reports"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_sample_digits(digits: Any, out_dir: Path) -> Path:
    """Save a 2x10 grid showing two sample 8x8 images for each digit 0-9."""
    fig, axes = plt.subplots(2, 10, figsize=(13, 3.2))
    for digit in range(10):
        idxs = np.where(digits.target == digit)[0][:2]
        for row_idx, img_idx in enumerate(idxs):
            ax = axes[row_idx, digit]
            ax.imshow(digits.images[img_idx], cmap="gray_r", vmin=0, vmax=16)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(f"Digit {digit}", fontsize=9, fontweight="bold")
    fig.suptitle("Sample 8x8 Handwritten Digits (Intensity 0-16)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "sample_digits.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_class_distribution(y_train: np.ndarray, y_test: np.ndarray, out_dir: Path) -> Path:
    """Save grouped bar chart of digit class counts across train and test splits."""
    classes = np.arange(10)
    train_counts = [int(np.sum(y_train == c)) for c in classes]
    test_counts = [int(np.sum(y_test == c)) for c in classes]

    x = np.arange(len(classes))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - width / 2, train_counts, width, label=f"Train ({len(y_train)})", color="#1d4ed8")
    b2 = ax.bar(x + width / 2, test_counts, width, label=f"Test ({len(y_test)})", color="#60a5fa")
    ax.bar_label(b1, padding=2, fontsize=8)
    ax.bar_label(b2, padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in classes])
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Sample Count")
    ax.set_title("Stratified 80/20 Class Distribution (Total: 1,797 Samples)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    out = out_dir / "class_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mean_images(digits: Any, out_dir: Path) -> Path:
    """Save mean 8x8 pixel template per digit class 0-9."""
    fig, axes = plt.subplots(2, 5, figsize=(9.5, 4.2))
    for digit, ax in enumerate(axes.flat):
        mean_img = digits.images[digits.target == digit].mean(axis=0)
        ax.imshow(mean_img, cmap="Blues", vmin=0, vmax=16)
        ax.set_title(f"Mean '{digit}'", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Class-Wise Mean Digit Prototypes (8x8)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "mean_images.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pca_charts(digits: Any, out_dir: Path) -> Tuple[Path, Path]:
    """Generate PCA 2D projection scatter plot and cumulative variance curve."""
    X_scaled = scale_pixels(digits.data)
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    proj = pca_2d.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    cmap = plt.get_cmap("tab10")
    for digit in range(10):
        mask = digits.target == digit
        ax.scatter(
            proj[mask, 0],
            proj[mask, 1],
            s=18,
            alpha=0.72,
            color=cmap(digit),
            label=str(digit),
        )
    ev1, ev2 = pca_2d.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev1:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev2:.1f}% variance)")
    ax.set_title("PCA 2D Projection of Scaled Digit Pixels")
    ax.legend(title="Digit", ncol=2, fontsize=8)
    ax.grid(alpha=0.2)
    out_2d = out_dir / "pca_2d.png"
    fig.savefig(out_2d, bbox_inches="tight")
    plt.close(fig)

    pca_full = PCA(random_state=RANDOM_STATE).fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    comps = np.arange(1, len(cum_var) + 1)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(comps, cum_var * 100, color="#1d4ed8", linewidth=2.2, label="Cumulative Variance (%)")
    ax.axhline(90, color="#d97706", linestyle="--", linewidth=1.2, label="90% Variance")
    ax.axhline(95, color="#dc2626", linestyle=":", linewidth=1.2, label="95% Variance")
    n90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n95 = int(np.searchsorted(cum_var, 0.95) + 1)
    ax.scatter([n90, n95], [cum_var[n90 - 1] * 100, cum_var[n95 - 1] * 100], color="#0f172a", zorder=5)
    ax.annotate(f"{n90} PCs (90%)", (n90, cum_var[n90 - 1] * 100), textcoords="offset points", xytext=(8, -12), fontsize=8)
    ax.annotate(f"{n95} PCs (95%)", (n95, cum_var[n95 - 1] * 100), textcoords="offset points", xytext=(8, -12), fontsize=8)
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("PCA Cumulative Explained Variance Curve")
    ax.set_ylim(0, 103)
    ax.legend()
    ax.grid(alpha=0.25)
    out_var = out_dir / "pca_variance.png"
    fig.savefig(out_var, bbox_inches="tight")
    plt.close(fig)
    return out_2d, out_var


def plot_model_comparison(metrics: Dict[str, Any], out_dir: Path) -> Path:
    """Plot 5-fold CV accuracy (with std) and test accuracy for all 6 models."""
    models = metrics["models"]
    names = [m["name"] for m in models]
    cv_means = [m["cv_mean"] * 100 for m in models]
    cv_stds = [m["cv_std"] * 100 for m in models]
    test_accs = [m["test_accuracy"] * 100 for m in models]

    y = np.arange(len(models))
    height = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(y + height / 2, cv_means, height, xerr=cv_stds, capsize=3, label="5-Fold CV Accuracy (%)", color="#1d4ed8")
    ax.barh(y - height / 2, test_accs, height, label="Test Accuracy (%)", color="#60a5fa")
    for idx, (cv_m, t_a, m) in enumerate(zip(cv_means, test_accs, models)):
        tag = " [Selected]" if m["selected"] else ""
        ax.text(max(cv_m, t_a) + 0.15, idx, f"CV {cv_m:.2f}% | Test {t_a:.2f}%{tag}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(90, 104.2)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("6-Model Comparison: 5-Fold Stratified CV vs Held-Out Test Accuracy", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    out = out_dir / "model_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(metrics: Dict[str, Any], out_dir: Path) -> Path:
    """Plot confusion matrix heatmap for the selected model on the 360 test samples."""
    cm = np.asarray(metrics["test_evaluation"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xlabel("Predicted Digit (argmax predict_proba)")
    ax.set_ylabel("True Digit")
    acc = metrics["test_evaluation"]["accuracy"] * 100
    errs = metrics["test_evaluation"]["errors"]
    ax.set_title(f"Test Confusion Matrix — {metrics['selected_model_name']} ({acc:.2f}% | {errs} errors)")

    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=9,
            )
    fig.tight_layout()
    out = out_dir / "confusion_matrix.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_learning_curve(model: Any, X_train: np.ndarray, y_train: np.ndarray, out_dir: Path) -> Path:
    """Plot 5-fold learning curve for the selected pipeline."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X_train,
        y_train,
        cv=cv,
        train_sizes=np.linspace(0.15, 1.0, 7),
        n_jobs=-1,
    )
    train_mean = train_scores.mean(axis=1) * 100
    train_std = train_scores.std(axis=1) * 100
    val_mean = val_scores.mean(axis=1) * 100
    val_std = val_scores.std(axis=1) * 100

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(train_sizes, train_mean, "o-", color="#1d4ed8", label="Training Accuracy")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, color="#1d4ed8", alpha=0.12)
    ax.plot(train_sizes, val_mean, "s-", color="#059669", label="5-Fold CV Accuracy")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, color="#059669", alpha=0.15)
    ax.set_xlabel("Training Set Size (samples)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Learning Curve — Selected SVM (RBF) Pipeline")
    ax.set_ylim(88, 100.8)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    out = out_dir / "learning_curve.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confidence_and_threshold(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Generate confidence histogram and threshold coverage-vs-accuracy trade-off chart."""
    preds, confidences, _ = predict_from_proba(model, X_test)
    correct = preds == y_test

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bins = np.linspace(0.0, 1.0, 21)
    ax.hist(confidences[correct], bins=bins, color="#2563eb", alpha=0.8, label=f"Correct ({int(np.sum(correct))})")
    ax.hist(confidences[~correct], bins=bins, color="#dc2626", alpha=0.9, label=f"Incorrect ({int(np.sum(~correct))})")
    ax.axvline(0.60, color="#d97706", linestyle="--", linewidth=1.6, label="Low/Medium Cutoff (0.60)")
    ax.axvline(0.90, color="#059669", linestyle="--", linewidth=1.6, label="Medium/High Cutoff (0.90)")
    ax.set_xlabel("Predicted Confidence (max predict_proba)")
    ax.set_ylabel("Test Image Count")
    ax.set_title("Test Confidence Distribution by Outcome and Confidence Band Thresholds")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    out_hist = out_dir / "confidence_histogram.png"
    fig.savefig(out_hist, bbox_inches="tight")
    plt.close(fig)

    thresholds = np.linspace(0.50, 0.99, 50)
    auto_rates = []
    auto_accs = []
    for thr in thresholds:
        accepted = confidences >= thr
        auto_rates.append(float(np.mean(accepted)) * 100.0)
        if np.any(accepted):
            auto_accs.append(float(accuracy_score(y_test[accepted], preds[accepted])) * 100.0)
        else:
            auto_accs.append(100.0)

    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    l1 = ax1.plot(thresholds, auto_accs, color="#1d4ed8", linewidth=2.2, label="Auto-Accept Accuracy (%)")
    l2 = ax2.plot(thresholds, auto_rates, color="#059669", linewidth=2.2, linestyle="-.", label="Auto-Accept Coverage (%)")
    l3 = ax1.axvline(0.90, color="#0f172a", linestyle="--", linewidth=1.4, label="Operational High Threshold (0.90)")
    ax1.set_xlabel("Confidence Threshold")
    ax1.set_ylabel("Accuracy on Accepted Samples (%)", color="#1d4ed8")
    ax2.set_ylabel("Share Auto-Accepted (%)", color="#059669")
    ax1.set_ylim(97.5, 100.3)
    ax2.set_ylim(45, 102)
    ax1.set_title("Confidence Threshold Trade-Off: Auto-Accept Accuracy vs Automation Coverage")
    lines = l1 + l2 + [l3]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="lower left")
    ax1.grid(alpha=0.25)
    out_trade = out_dir / "threshold_tradeoff.png"
    fig.savefig(out_trade, bbox_inches="tight")
    plt.close(fig)
    return out_hist, out_trade


def generate_all_charts(out_dir: Path = REPORTS_DIR) -> list[Path]:
    """Generate all non-noise charts in reports/ from saved model and metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise FileNotFoundError("Run `python -m ml.train` before generating evaluation charts.")

    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as fp:
        metrics = json.load(fp)

    X_train, X_test, y_train, y_test, digits = load_and_split_digits()
    generated = [
        plot_sample_digits(digits, out_dir),
        plot_class_distribution(y_train, y_test, out_dir),
        plot_mean_images(digits, out_dir),
        *plot_pca_charts(digits, out_dir),
        plot_model_comparison(metrics, out_dir),
        plot_confusion_matrix(metrics, out_dir),
        plot_learning_curve(model, X_train, y_train, out_dir),
        *plot_confidence_and_threshold(model, X_test, y_test, out_dir),
    ]
    return generated


def main() -> None:
    """CLI entry point for generating all evaluation charts."""
    paths = generate_all_charts()
    print(f"Generated {len(paths)} evaluation charts:")
    for path in paths:
        print(f" - {path}")


if __name__ == "__main__":
    main()
