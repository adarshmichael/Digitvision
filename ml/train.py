"""Model comparison, selection, and artifact generation for DigitVision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from ml.prep import (
    BATCH_CSV_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    export_test_batch,
    load_and_split_digits,
    make_pixel_scaler,
)

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "digit_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

HIGH_THRESHOLD = 0.90
MEDIUM_THRESHOLD = 0.60

CONFIDENCE_BANDS = {
    "High": {
        "threshold": ">= 0.90",
        "action": "Auto-accept the digit",
    },
    "Medium": {
        "threshold": "0.60 - 0.90",
        "action": "Quick visual check by a reviewer",
    },
    "Low": {
        "threshold": "< 0.60",
        "action": "Manual entry by a reviewer",
    },
}


def predict_from_proba(model: Any, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict digits and confidences strictly via argmax of predict_proba."""
    proba = model.predict_proba(X)
    indices = np.argmax(proba, axis=1)
    classes = getattr(model, "classes_", np.arange(proba.shape[1]))
    preds = np.asarray(classes[indices], dtype=int)
    confidences = np.max(proba, axis=1)
    return preds, confidences, proba


def proba_accuracy_scorer(estimator: Any, X: np.ndarray, y: np.ndarray) -> float:
    """Custom sklearn scorer using argmax(predict_proba) instead of estimator.predict."""
    preds, _, _ = predict_from_proba(estimator, X)
    return float(accuracy_score(y, preds))


def classify_confidence(confidence: float) -> Tuple[str, str]:
    """Map a probability score to its confidence band and reviewer action."""
    if confidence >= HIGH_THRESHOLD:
        return "High", CONFIDENCE_BANDS["High"]["action"]
    if confidence >= MEDIUM_THRESHOLD:
        return "Medium", CONFIDENCE_BANDS["Medium"]["action"]
    return "Low", CONFIDENCE_BANDS["Low"]["action"]


def build_pipeline(estimator: Any) -> Pipeline:
    """Wrap the shared pixel scaler FunctionTransformer with a classifier."""
    return Pipeline(
        steps=[
            ("scaler", make_pixel_scaler()),
            ("model", estimator),
        ]
    )


def get_candidate_models() -> List[Tuple[str, str, Any]]:
    """Return the 5 fixed candidate models for 5-fold CV comparison."""
    return [
        (
            "logistic_regression",
            "Logistic Regression",
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        (
            "knn_3",
            "KNN (k=3)",
            KNeighborsClassifier(n_neighbors=3),
        ),
        (
            "random_forest_300",
            "Random Forest (300 trees)",
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "mlp_64",
            "MLP (64,)",
            MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=RANDOM_STATE),
        ),
        (
            "svm_rbf",
            "SVM (RBF)",
            SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        ),
    ]


def evaluate_on_test(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set using argmax(predict_proba)."""
    preds, confidences, _ = predict_from_proba(model, X_test)
    acc = float(accuracy_score(y_test, preds))
    macro_f1 = float(f1_score(y_test, preds, average="macro"))
    errors = int(np.sum(preds != y_test))
    cm = confusion_matrix(y_test, preds).tolist()
    report = classification_report(y_test, preds, output_dict=True)

    band_counts = {"High": 0, "Medium": 0, "Low": 0}
    band_correct = {"High": 0, "Medium": 0, "Low": 0}
    misclassified = []

    for idx, (true_y, pred_y, conf) in enumerate(zip(y_test, preds, confidences)):
        band, _ = classify_confidence(float(conf))
        band_counts[band] += 1
        if int(true_y) == int(pred_y):
            band_correct[band] += 1
        else:
            misclassified.append(
                {
                    "test_index": int(idx),
                    "true_label": int(true_y),
                    "predicted_digit": int(pred_y),
                    "confidence": round(float(conf), 6),
                    "band": band,
                }
            )

    band_accuracies = {
        band: round(band_correct[band] / band_counts[band], 6) if band_counts[band] else None
        for band in ("High", "Medium", "Low")
    }

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "errors": errors,
        "total": int(len(y_test)),
        "confusion_matrix": cm,
        "classification_report": report,
        "band_counts": band_counts,
        "band_accuracies": band_accuracies,
        "misclassified": misclassified,
    }


def compute_threshold_tradeoff(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> List[Dict[str, Any]]:
    """Precompute auto-accepted percentage and errors let through across thresholds 0.50-0.99."""
    preds, confidences, _ = predict_from_proba(model, X_test)
    total = int(len(y_test))
    rows: List[Dict[str, Any]] = []
    for step in range(50, 100):
        thr = round(step / 100.0, 2)
        accepted = confidences >= thr
        acc_count = int(np.sum(accepted))
        errors_through = int(np.sum(accepted & (preds != y_test)))
        acc_on_accepted = (
            round(float(accuracy_score(y_test[accepted], preds[accepted])), 6)
            if acc_count > 0
            else 1.0
        )
        rows.append(
            {
                "threshold": thr,
                "auto_accepted_count": acc_count,
                "auto_accepted_pct": round(float((acc_count / total) * 100.0), 2),
                "errors_let_through": errors_through,
                "accepted_accuracy": acc_on_accepted,
                "review_count": int(total - acc_count),
            }
        )
    return rows


def select_best_model(results: List[Dict[str, Any]]) -> str:
    """Select best CV model, accepting Tuned SVM only if it beats default SVM by > 1 CV std."""
    by_key = {item["key"]: item for item in results}
    best_non_tuned = max(
        (item for item in results if item["key"] != "tuned_svm"),
        key=lambda item: item["cv_mean"],
    )
    tuned = by_key["tuned_svm"]
    default_svm = by_key["svm_rbf"]

    if best_non_tuned["key"] != "svm_rbf":
        if tuned["cv_mean"] > best_non_tuned["cv_mean"]:
            return "tuned_svm"
        return best_non_tuned["key"]

    margin = tuned["cv_mean"] - default_svm["cv_mean"]
    if margin > default_svm["cv_std"]:
        return "tuned_svm"
    return "svm_rbf"


def train_and_select(save_artifacts: bool = True) -> Dict[str, Any]:
    """Run the full training, CV comparison, selection, and test evaluation pipeline."""
    X_train, X_test, y_train, y_test, digits = load_and_split_digits()
    if save_artifacts:
        export_test_batch(X_test, y_test, BATCH_CSV_PATH)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fitted_pipelines: Dict[str, Pipeline] = {}
    results: List[Dict[str, Any]] = []

    for key, name, estimator in get_candidate_models():
        pipeline = build_pipeline(estimator)
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=proba_accuracy_scorer,
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        fitted_pipelines[key] = pipeline

        test_eval = evaluate_on_test(pipeline, X_test, y_test)
        params = {k: v for k, v in estimator.get_params().items() if k in ("C", "gamma", "kernel", "n_neighbors", "n_estimators", "hidden_layer_sizes", "max_iter")}
        results.append(
            {
                "key": key,
                "name": name,
                "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
                "cv_mean": round(float(np.mean(cv_scores)), 6),
                "cv_std": round(float(np.std(cv_scores)), 6),
                "cv_scores": [round(float(s), 6) for s in cv_scores],
                "test_accuracy": test_eval["accuracy"],
                "test_macro_f1": test_eval["macro_f1"],
                "test_errors": test_eval["errors"],
                "selected": False,
            }
        )

    tuned_pipeline = build_pipeline(SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
    param_grid = {
        "model__C": [1, 5, 10, 50],
        "model__gamma": [0.01, 0.05, 0.1, 0.5],
    }
    grid = GridSearchCV(
        estimator=tuned_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=proba_accuracy_scorer,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_idx = int(grid.best_index_)
    tuned_cv_mean = float(grid.cv_results_["mean_test_score"][best_idx])
    tuned_cv_std = float(grid.cv_results_["std_test_score"][best_idx])
    tuned_cv_scores = [
        float(grid.cv_results_[f"split{fold_idx}_test_score"][best_idx])
        for fold_idx in range(5)
    ]

    fitted_pipelines["tuned_svm"] = grid.best_estimator_
    tuned_test_eval = evaluate_on_test(grid.best_estimator_, X_test, y_test)
    results.append(
        {
            "key": "tuned_svm",
            "name": "Tuned SVM (GridSearchCV)",
            "params": {
                "C": int(grid.best_params_["model__C"]),
                "gamma": float(grid.best_params_["model__gamma"]),
                "kernel": "rbf",
            },
            "cv_mean": round(tuned_cv_mean, 6),
            "cv_std": round(tuned_cv_std, 6),
            "cv_scores": [round(float(s), 6) for s in tuned_cv_scores],
            "test_accuracy": tuned_test_eval["accuracy"],
            "test_macro_f1": tuned_test_eval["macro_f1"],
            "test_errors": tuned_test_eval["errors"],
            "selected": False,
        }
    )

    selected_key = select_best_model(results)
    selected_entry = next(item for item in results if item["key"] == selected_key)
    selected_entry["selected"] = True
    selected_pipeline = fitted_pipelines[selected_key]
    selected_test_eval = evaluate_on_test(selected_pipeline, X_test, y_test)

    default_svm = next(item for item in results if item["key"] == "svm_rbf")
    tuned_svm = next(item for item in results if item["key"] == "tuned_svm")
    selection_margin = round(tuned_svm["cv_mean"] - default_svm["cv_mean"], 6)

    metrics_payload: Dict[str, Any] = {
        "dataset": {
            "name": "sklearn.datasets.load_digits",
            "n_samples": int(digits.data.shape[0]),
            "n_features": int(digits.data.shape[1]),
            "n_classes": int(len(digits.target_names)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "random_state": RANDOM_STATE,
        },
        "preprocessing": {
            "transformer": "FunctionTransformer(scale_pixels)",
            "formula": "pixels / 16.0",
            "rationale": "Preserves zero-intensity border pixels without amplifying border noise.",
        },
        "cv": {
            "method": "StratifiedKFold",
            "n_splits": 5,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "prediction_method": "argmax(predict_proba)",
        },
        "selection_rule": (
            "Pick highest 5-fold CV accuracy; accept Tuned SVM over default SVM (RBF) "
            "only if tuned CV mean exceeds default CV mean by more than 1 default CV std."
        ),
        "selection_comparison": {
            "default_svm_cv_mean": default_svm["cv_mean"],
            "default_svm_cv_std": default_svm["cv_std"],
            "tuned_svm_cv_mean": tuned_svm["cv_mean"],
            "margin": selection_margin,
            "beats_by_more_than_one_std": bool(selection_margin > default_svm["cv_std"]),
        },
        "selected_model_key": selected_key,
        "selected_model_name": selected_entry["name"],
        "models": results,
        "test_evaluation": selected_test_eval,
        "threshold_tradeoff": compute_threshold_tradeoff(selected_pipeline, X_test, y_test),
        "confidence_bands": CONFIDENCE_BANDS,
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(selected_pipeline, MODEL_PATH)
        with open(METRICS_PATH, "w", encoding="utf-8") as fp:
            json.dump(metrics_payload, fp, indent=2)

    return metrics_payload


def main() -> None:
    """Train all candidate models, apply selection rule, and persist model + metrics."""
    payload = train_and_select(save_artifacts=True)
    print(f"Selected model: {payload['selected_model_name']} ({payload['selected_model_key']})")
    print(
        f"Selection check: tuned - default = {payload['selection_comparison']['margin']:+.6f} "
        f"(default std = {payload['selection_comparison']['default_svm_cv_std']:.6f})"
    )
    print("-" * 78)
    print(f"{'Model':<28} {'CV Mean':>10} {'CV Std':>10} {'Test Acc':>10} {'Macro F1':>10} {'Sel':>5}")
    print("-" * 78)
    for row in payload["models"]:
        mark = "*" if row["selected"] else ""
        print(
            f"{row['name']:<28} {row['cv_mean']:>10.4f} {row['cv_std']:>10.4f} "
            f"{row['test_accuracy']:>10.4f} {row['test_macro_f1']:>10.4f} {mark:>5}"
        )
    print("-" * 78)
    te = payload["test_evaluation"]
    print(f"Test evaluation ({te['total']} samples): accuracy={te['accuracy']:.6f}, macro_f1={te['macro_f1']:.6f}, errors={te['errors']}")
    print(f"Confidence bands: {te['band_counts']}")


if __name__ == "__main__":
    main()
