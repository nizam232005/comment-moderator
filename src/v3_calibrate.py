"""
V3: Train on the 70% train split, calibrate probabilities, and tune thresholds on
the 15% validation split (never touching the 15% test split).

Fixes two shortcuts from V0/V1:
  1. Uses the 70/15/15 split from split_data.py so test data stays locked.
  2. Calibrates logistic regression probabilities (which were distorted by
     class_weight="balanced") using 5-fold cross-validation on the train split,
     then compares uncalibrated vs sigmoid vs isotonic on the validation split.

Run from the project root:
    python src/v3_calibrate.py
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).parent))
from split_data import load_splits  # noqa: E402
from v0_baseline import MODELS_DIR, RESULTS_DIR, SEED  # noqa: E402
from v0_confidence import band_table, print_table  # noqa: E402

VERSION = "v3_calibrated"
CALIBRATION_CV = 5
LOW_CANDIDATES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
HIGH_CANDIDATES = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
TARGET_AUTO_ACCURACY = 0.99


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Weighted average |predicted_prob - actual_toxic_rate| across equal-width bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & ((probs < hi) if hi < 1.0 else (probs <= hi))
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Calibration + classification metrics on predicted probabilities."""
    preds = (probs >= threshold).astype(int)
    return {
        "brier_score": round(float(brier_score_loss(y_true, probs)), 5),
        "ece_10bin": round(expected_calibration_error(y_true, probs, n_bins=10), 5),
        "log_loss": round(float(log_loss(y_true, probs)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 5),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 5),
        "f1_at_0_5": round(float(f1_score(y_true, preds)), 4),
        "precision_at_0_5": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall_at_0_5": round(float(recall_score(y_true, preds, zero_division=0)), 4),
    }


def tune_decision_threshold(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Find the binary threshold on validation that maximizes toxic F1."""
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for thr in np.round(np.arange(0.10, 0.91, 0.02), 2):
        preds = (probs >= thr).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best["f1"]:
            best = {
                "threshold": float(thr),
                "f1": round(f1, 4),
                "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            }
    return best


def router_sweep(probs: np.ndarray, y: np.ndarray, decision_threshold: float) -> list[dict]:
    """Simulate: <= low -> allow, >= high -> high-risk/review, between -> escalate to LLM."""
    pred = (probs >= decision_threshold).astype(int)
    wrong = pred != y
    total_errors = int(wrong.sum())
    rows = []
    for low in LOW_CANDIDATES:
        for high in HIGH_CANDIDATES:
            if low >= high:
                continue
            auto = (probs <= low) | (probs >= high)
            esc = ~auto
            auto_acc = float((pred == y)[auto].mean()) if auto.any() else 0.0
            rows.append(
                {
                    "low": low,
                    "high": high,
                    "auto_resolved_share": round(float(auto.mean()), 4),
                    "escalated_share": round(float(esc.mean()), 4),
                    "accuracy_on_auto": round(auto_acc, 4),
                    "errors_left_in_auto": int((wrong & auto).sum()),
                    "share_of_all_errors_escalated": round(
                        float((wrong & esc).sum() / total_errors) if total_errors else 0.0,
                        4,
                    ),
                }
            )
    return rows


def pick_recommended_router(sweep: list[dict], target_acc: float = TARGET_AUTO_ACCURACY) -> dict:
    """Pick cutoffs maximizing auto-resolved traffic while keeping auto accuracy >= target_acc."""
    qualifying = [r for r in sweep if r["accuracy_on_auto"] >= target_acc]
    if qualifying:
        return max(qualifying, key=lambda r: (r["auto_resolved_share"], r["accuracy_on_auto"]))
    return max(sweep, key=lambda r: (r["accuracy_on_auto"], r["auto_resolved_share"]))


def measure_end_to_end_latency_ms(vectorizer, model, texts, n_samples: int = 2000) -> float:
    """Measure combined TF-IDF transform + predict_proba latency per comment."""
    sample = texts.iloc[:n_samples]
    t0 = time.time()
    X = vectorizer.transform(sample)
    model.predict_proba(X)
    elapsed_ms = (time.time() - t0) * 1000
    return round(elapsed_ms / len(sample), 4)


def main():
    texts, y, splits = load_splits()
    train_idx = splits["train"]
    val_idx = splits["val"]

    X_train_txt = texts.iloc[train_idx]
    y_train = y.iloc[train_idx].values
    X_val_txt = texts.iloc[val_idx]
    y_val = y.iloc[val_idx].values

    vectorizer = TfidfVectorizer(
        max_features=50_000, ngram_range=(1, 2), sublinear_tf=True, min_df=3
    )
    X_train = vectorizer.fit_transform(X_train_txt)
    X_val = vectorizer.transform(X_val_txt)

    def make_base():
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)

    # 1. Uncalibrated baseline (on 70% train)
    t0 = time.time()
    uncalibrated = make_base()
    uncalibrated.fit(X_train, y_train)
    uncal_seconds = round(time.time() - t0, 2)

    # 2. Calibrated models via 5-fold CV on 70% train (keeps val 100% unseen)
    models = {"uncalibrated": uncalibrated}
    train_times = {"uncalibrated": uncal_seconds}
    for method in ("sigmoid", "isotonic"):
        t0 = time.time()
        cal = CalibratedClassifierCV(make_base(), method=method, cv=CALIBRATION_CV)
        cal.fit(X_train, y_train)
        models[method] = cal
        train_times[method] = round(time.time() - t0, 2)

    # 3. Evaluate calibration quality on 15% validation
    val_probs = {name: m.predict_proba(X_val)[:, 1] for name, m in models.items()}
    comparison = {name: evaluate_probs(y_val, p) for name, p in val_probs.items()}

    print("== Calibration comparison on VALIDATION split (lower Brier / ECE is better) ==")
    comp_rows = [
        {"method": name, "train_s": train_times[name], **metrics}
        for name, metrics in comparison.items()
    ]
    print_table(
        comp_rows,
        ["method", "brier_score", "ece_10bin", "log_loss", "f1_at_0_5", "train_s"],
    )

    # Pick lowest ECE (tie-break on Brier score) among calibrated methods
    best_name = min(("sigmoid", "isotonic"), key=lambda k: (comparison[k]["ece_10bin"], comparison[k]["brier_score"]))
    best_model = models[best_name]
    best_probs = val_probs[best_name]

    # 4. Band tables: uncalibrated vs best calibrated
    print("== Validation score bands: UNCALIBRATED ==")
    uncal_bands = band_table(val_probs["uncalibrated"], y_val)
    print_table(uncal_bands, ["band", "share_of_traffic", "actual_toxic_rate", "accuracy"])

    print(f"== Validation score bands: CALIBRATED ({best_name}) ==")
    cal_bands = band_table(best_probs, y_val)
    print_table(cal_bands, ["band", "share_of_traffic", "actual_toxic_rate", "accuracy"])

    # 5. Tune decision threshold & router cutoffs on validation
    best_decision = tune_decision_threshold(y_val, best_probs)
    sweep = router_sweep(best_probs, y_val, decision_threshold=best_decision["threshold"])
    recommended = pick_recommended_router(sweep, target_acc=TARGET_AUTO_ACCURACY)

    print(
        f"Best binary threshold on val ({best_name}): "
        f"{best_decision['threshold']:.2f} -> F1={best_decision['f1']:.4f} "
        f"(P={best_decision['precision']:.4f}, R={best_decision['recall']:.4f})\n"
    )
    print("== Validation router sweep (calibrated) ==")
    print_table(
        sweep,
        [
            "low",
            "high",
            "auto_resolved_share",
            "accuracy_on_auto",
            "errors_left_in_auto",
            "share_of_all_errors_escalated",
        ],
    )
    print(
        f"Recommended router cutoffs (target auto accuracy >= {TARGET_AUTO_ACCURACY:.0%}): "
        f"low={recommended['low']}, high={recommended['high']} -> "
        f"auto-resolves {recommended['auto_resolved_share']:.1%} at "
        f"{recommended['accuracy_on_auto']:.2%} accuracy "
        f"(escalates {recommended['escalated_share']:.1%}, catching "
        f"{recommended['share_of_all_errors_escalated']:.1%} of errors)\n"
    )

    # 6. End-to-end latency (vectorizer + calibrated predict_proba)
    e2e_ms = measure_end_to_end_latency_ms(vectorizer, best_model, X_val_txt)
    print(f"End-to-end classifier latency (TF-IDF + {best_name}): {e2e_ms:.4f} ms/comment")

    # 7. Save model bundle + validation results (test split remains untouched)
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"{VERSION}.joblib"
    joblib.dump(
        {
            "version": VERSION,
            "seed": SEED,
            "vectorizer": vectorizer,
            "model": best_model,
            "uncalibrated_model": uncalibrated,
            "calibration_method": best_name,
            "decision_threshold": best_decision["threshold"],
            "recommended_router": {"low": recommended["low"], "high": recommended["high"]},
        },
        model_path,
    )
    print(f"Saved model -> {model_path}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{VERSION}.json"
    out = {
        "version": VERSION,
        "split_counts": splits["counts"],
        "evaluated_on": "val",
        "test_split_untouched": True,
        "calibration_cv_folds": CALIBRATION_CV,
        "selected_calibration": best_name,
        "train_seconds": train_times,
        "e2e_predict_ms_per_comment": e2e_ms,
        "comparison": comparison,
        "best_decision_threshold": best_decision,
        "recommended_router": recommended,
        "bands": {"uncalibrated": uncal_bands, best_name: cal_bands},
        "router_sweep": sweep,
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved metrics -> {out_path}")


if __name__ == "__main__":
    main()
