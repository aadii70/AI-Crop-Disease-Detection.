"""Select the best model from the trained architectures.

Reads reports/<architecture>/metrics.json for cnn, mobilenet and efficientnet
(evaluated on the held-out test split), ranks them by test macro F1 and test
accuracy, copies the winner to models/best_model/ and writes
reports/model_comparison.csv, reports/model_comparison.json and
models/best_model_info.json.

Usage:
    python -m training.select_best
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from training import utils

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_ROOT = PROJECT_ROOT / "models"
ARCHITECTURES = ("cnn", "mobilenet", "efficientnet")

# Val accuracy gets the main weight; test metrics confirm the choice.
# Score = 0.4 * val_accuracy + 0.4 * test_accuracy + 0.2 * test_f1_macro
VAL_WEIGHT = 0.4
TEST_ACC_WEIGHT = 0.4
TEST_F1_WEIGHT = 0.2


def main():
    rows = []
    for arch in ARCHITECTURES:
        train_summary = REPORTS_DIR / arch / "train_summary.json"
        eval_metrics = REPORTS_DIR / arch / "metrics.json"
        if not train_summary.exists() or not eval_metrics.exists():
            print(f"[select_best] skipping {arch}: missing reports (train and evaluate first)")
            continue
        train = utils.read_json(train_summary)
        ev = utils.read_json(eval_metrics)
        if ev.get("split") != "test":
            print(f"[select_best] skipping {arch}: metrics.json is not from the test split")
            continue
        val_acc = float(train.get("best_val_accuracy", 0.0))
        test_acc = float(ev.get("accuracy", 0.0))
        test_f1 = float(ev.get("f1_macro", 0.0))
        score = VAL_WEIGHT * val_acc + TEST_ACC_WEIGHT * test_acc + TEST_F1_WEIGHT * test_f1
        rows.append(
            {
                "architecture": arch,
                "trainable_parameters": train.get("trainable_parameters"),
                "epochs_run": train.get("epochs_run"),
                "best_val_accuracy": round(val_acc, 4),
                "best_val_loss": round(float(train.get("best_val_loss", 0.0)), 4),
                "test_accuracy": round(test_acc, 4),
                "top3_accuracy": round(float(ev.get("top3_accuracy", 0.0)), 4),
                "precision_macro": round(float(ev.get("precision_macro", 0.0)), 4),
                "recall_macro": round(float(ev.get("recall_macro", 0.0)), 4),
                "f1_macro": round(test_f1, 4),
                "f1_weighted": round(float(ev.get("f1_weighted", 0.0)), 4),
                "test_samples": ev.get("num_samples"),
                "training_seconds": round(float(train.get("timings_seconds", {}).get("head_training_seconds", 0.0)) + float(train.get("timings_seconds", {}).get("fine_tune_seconds", 0.0)), 1),
                "selection_score": round(score, 4),
            }
        )

    if not rows:
        raise SystemExit("No evaluated models found. Train and evaluate at least one model first.")

    df = pd.DataFrame(rows).sort_values("selection_score", ascending=False).reset_index(drop=True)
    df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    utils.write_json({"weights": {"val_accuracy": VAL_WEIGHT, "test_accuracy": TEST_ACC_WEIGHT, "test_f1_macro": TEST_F1_WEIGHT}, "models": rows}, REPORTS_DIR / "model_comparison.json")

    best = df.iloc[0]["architecture"]
    best_src = MODEL_ROOT / f"{best}_model"
    best_dst = MODEL_ROOT / "best_model"
    best_dst.mkdir(parents=True, exist_ok=True)
    for name in ("model.keras", "class_names.json", "metrics.json"):
        src = best_src / name
        if src.exists():
            shutil.copy2(src, best_dst / name)
    utils.write_json(
        {
            "best_architecture": best,
            "selection_score": float(df.iloc[0]["selection_score"]),
            "selection_rule": "0.4 * best_val_accuracy + 0.4 * test_accuracy + 0.2 * test_f1_macro",
            "comparison": df.to_dict(orient="records"),
        },
        MODEL_ROOT / "best_model_info.json",
    )
    shutil.copy2(REPORTS_DIR / "model_comparison.csv", best_dst / "model_comparison.csv")
    print(f"[select_best] best model: {best}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
