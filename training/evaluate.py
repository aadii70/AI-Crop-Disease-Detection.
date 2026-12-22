"""Evaluate a trained model on a dataset split and write full reports.

Usage:
    python -m training.evaluate --architecture mobilenet --split test
    python -m training.evaluate --architecture cnn --split validation

Outputs (reports/<architecture>/):
    metrics.json                  - all scalar metrics + confusion matrix
    per_class_metrics.csv         - precision, recall, F1, support per class
    classification_report.csv     - scikit-learn classification report
    confusion_matrix.png          - raw counts
    confusion_matrix_normalized.png
    test_predictions.csv          - one row per test image (only for --split test)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training import data as data_utils
from training import utils

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a trained crop disease model")
    parser.add_argument("--architecture", choices=("cnn", "mobilenet", "efficientnet"), default="mobilenet")
    parser.add_argument("--model-path", default=None, help="Default: models/<architecture>_model/model.keras")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "dataset"))
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output-dir", default=None, help="Default: reports/<architecture>")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def evaluate_model(args):
    import tensorflow as tf

    utils.configure_tf_threads(args.threads)
    t0 = time.time()

    architecture = args.architecture
    model_dir = DEFAULT_MODEL_ROOT / f"{architecture}_model"
    model_path = Path(args.model_path) if args.model_path else model_dir / "model.keras"
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_REPORTS_DIR / architecture
    output_dir.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first with training.train.")

    class_names_path = model_dir / "class_names.json"
    if not class_names_path.exists():
        class_names_path = DEFAULT_MODEL_ROOT / "class_names.json"
    if class_names_path.exists():
        class_names = data_utils.load_class_names(class_names_path)
    else:
        class_names = data_utils.get_class_names(args.data_dir)
    num_classes = len(class_names)

    data_dir = Path(args.data_dir) / args.split
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {data_dir}")

    ds = tf.keras.utils.image_dataset_from_directory(
        str(data_dir),
        labels="inferred",
        label_mode="int",
        class_names=list(class_names),
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        interpolation="bilinear",
    )

    model = tf.keras.models.load_model(model_path)

    y_true, y_prob = [], []
    dataset_paths = []
    for images, labels in ds:
        probs = model(images, training=False).numpy()
        y_prob.append(probs)
        y_true.append(labels.numpy())
        # tf.data with shuffle=False keeps the file order, same as ds.file_paths
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    ds_paths = list(getattr(ds, "file_paths", []))

    metrics = utils.compute_metrics(y_true, y_prob, class_names)
    y_pred = np.argmax(y_prob, axis=1)
    confidences = np.max(y_prob, axis=1)

    cm = np.asarray(metrics["confusion_matrix"])
    report = {
        "architecture": architecture,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)) if model_path.is_relative_to(PROJECT_ROOT) else str(model_path),
        "split": args.split,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_seconds": None,
        **metrics,
    }

    utils.write_json(report, output_dir / "metrics.json")

    per_class_df = pd.DataFrame(metrics["per_class"])
    per_class_df.to_csv(output_dir / "per_class_metrics.csv", index=False)

    report_rows = []
    for name in class_names:
        idx = class_names.index(name)
        report_rows.append(
            {
                "class": name,
                "precision": metrics["per_class"][idx]["precision"],
                "recall": metrics["per_class"][idx]["recall"],
                "f1_score": metrics["per_class"][idx]["f1_score"],
                "support": metrics["per_class"][idx]["support"],
            }
        )
    pd.DataFrame(report_rows).to_csv(output_dir / "classification_report.csv", index=False)

    if args.split == "test":
        pred_df = pd.DataFrame(
            {
                "image": [Path(p).name for p in ds_paths] if ds_paths else [f"sample_{i}" for i in range(len(y_true))],
                "true_class": [class_names[i] for i in y_true],
                "predicted_class": [class_names[i] for i in y_pred],
                "confidence": confidences.round(4),
                "correct": y_true == y_pred,
            }
        )
        pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    if not args.no_plots:
        utils.plot_confusion_matrix(
            cm, class_names, output_dir / "confusion_matrix.png",
            normalize=False, title=f"{architecture} - confusion matrix ({args.split})",
        )
        utils.plot_confusion_matrix(
            cm, class_names, output_dir / "confusion_matrix_normalized.png",
            normalize=True, title=f"{architecture} - normalized confusion matrix ({args.split})",
        )
        utils.plot_confusion_matrix(
            cm, class_names, DEFAULT_REPORTS_DIR / "figures" / f"{architecture}_confusion_matrix.png",
            normalize=True, title=f"{architecture} - normalized confusion matrix ({args.split})",
        )

    report["evaluation_seconds"] = round(time.time() - t0, 1)
    utils.write_json(report, output_dir / "metrics.json")

    print(
        f"[evaluate] {architecture} ({args.split}): accuracy={metrics['accuracy']:.4f} "
        f"top3={metrics['top3_accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f} "
        f"precision_macro={metrics['precision_macro']:.4f} recall_macro={metrics['recall_macro']:.4f} "
        f"samples={metrics['num_samples']}",
        flush=True,
    )
    return report


def main(argv=None):
    args = parse_args(argv)
    evaluate_model(args)


if __name__ == "__main__":
    main()
