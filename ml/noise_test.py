"""Gaussian noise robustness evaluation (sigma 0-5) comparing scaling strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.prep import PROJECT_ROOT, RANDOM_STATE, load_and_split_digits
from ml.train import METRICS_PATH, MODEL_PATH, predict_from_proba

REPORTS_DIR = PROJECT_ROOT / "reports"
SIGMA_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]


def run_noise_experiment(out_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    """Benchmark saved /16 pipeline vs StandardScaler SVM under Gaussian noise sigma 0-5."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run `python -m ml.train` before running noise robustness tests.")

    scaled_svm = joblib.load(MODEL_PATH)
    X_train, X_test, y_train, y_test, _ = load_and_split_digits()

    std_svm = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ]
    )
    std_svm.fit(X_train, y_train)

    rng = np.random.default_rng(RANDOM_STATE)
    rows: List[Dict[str, float]] = []

    for sigma in SIGMA_VALUES:
        if sigma == 0.0:
            X_noisy = X_test.copy()
        else:
            noise = rng.normal(loc=0.0, scale=sigma, size=X_test.shape)
            X_noisy = np.clip(X_test + noise, 0.0, 16.0)

        preds_scaled, conf_scaled, _ = predict_from_proba(scaled_svm, X_noisy)
        preds_std, conf_std, _ = predict_from_proba(std_svm, X_noisy)

        rows.append(
            {
                "sigma": float(sigma),
                "function_scaler_accuracy": round(float(accuracy_score(y_test, preds_scaled)), 6),
                "function_scaler_mean_confidence": round(float(np.mean(conf_scaled)), 6),
                "standard_scaler_accuracy": round(float(accuracy_score(y_test, preds_std)), 6),
                "standard_scaler_mean_confidence": round(float(np.mean(conf_std)), 6),
            }
        )

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sigmas = [r["sigma"] for r in rows]
    acc_func = [r["function_scaler_accuracy"] * 100 for r in rows]
    acc_std = [r["standard_scaler_accuracy"] * 100 for r in rows]
    conf_func = [r["function_scaler_mean_confidence"] * 100 for r in rows]

    ax.plot(sigmas, acc_func, "o-", color="#1d4ed8", linewidth=2.3, label="Selected SVM + FunctionTransformer (/16)")
    ax.plot(sigmas, acc_std, "s--", color="#dc2626", linewidth=2.0, label="SVM + StandardScaler (amplifies border noise)")
    ax.plot(sigmas, conf_func, "^:", color="#059669", linewidth=1.8, label="Selected SVM Mean Confidence (%)")
    ax.set_xlabel("Gaussian Noise Standard Deviation (sigma, pixel scale 0-16)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Noise Robustness (Gaussian sigma 0-5): FunctionTransformer vs StandardScaler")
    ax.set_xticks(np.arange(0, 5.5, 0.5))
    ax.set_ylim(0, 106)
    ax.legend(loc="center right", framealpha=0.95)
    ax.grid(alpha=0.25)

    out_path = out_dir / "noise_robustness.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as fp:
            metrics = json.load(fp)
        metrics["noise_robustness"] = rows
        with open(METRICS_PATH, "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)

    return {"chart": str(out_path), "results": rows}


def main() -> None:
    """Run Gaussian noise robustness benchmark and print summary table."""
    summary = run_noise_experiment()
    print(f"Saved noise robustness chart: {summary['chart']}")
    print(f"{'Sigma':>6} {'FuncScaler Acc':>16} {'StdScaler Acc':>15} {'Mean Conf':>12}")
    for row in summary["results"]:
        print(
            f"{row['sigma']:>6.1f} {row['function_scaler_accuracy']:>16.4f} "
            f"{row['standard_scaler_accuracy']:>15.4f} {row['function_scaler_mean_confidence']:>12.4f}"
        )


if __name__ == "__main__":
    main()
