"""Shared utilities: seeding, metrics, plots and JSON helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def configure_tf_threads(threads=0):
    """Limit TensorFlow CPU threads. 0 = let TensorFlow decide."""
    if threads and threads > 0:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, threads // 2))


def write_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot serialise {type(obj)}")


def compute_metrics(y_true, y_prob, class_names):
    """Compute accuracy, top-3 accuracy, precision/recall/F1 and confusion matrix."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = np.argmax(y_prob, axis=1)
    labels = list(range(len(class_names)))

    top3 = min(3, len(class_names))
    top3_idx = np.argsort(y_prob, axis=1)[:, -top3:]
    top3_accuracy = float(np.mean([t in row for t, row in zip(y_true, top3_idx)]))

    report_dict = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = []
    for name in class_names:
        row = report_dict.get(name, {})
        per_class.append(
            {
                "class": name,
                "precision": float(row.get("precision", 0.0)),
                "recall": float(row.get("recall", 0.0)),
                "f1_score": float(row.get("f1-score", 0.0)),
                "support": int(row.get("support", 0)),
            }
        )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": top3_accuracy,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "num_samples": int(len(y_true)),
        "num_classes": int(len(class_names)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(cm, class_names, path, normalize=False, title=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm, dtype=float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    size = max(10, len(class_names) * 0.42)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 20,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title or ("Normalized confusion matrix" if normalize else "Confusion matrix"))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history, path, title="Training history"):
    """Plot accuracy and loss curves. `history` is a dict of lists."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history.get("accuracy", [])) + 1)

    axes[0].plot(epochs, history.get("accuracy", []), "o-", label="train accuracy")
    axes[0].plot(epochs, history.get("val_accuracy", []), "o-", label="validation accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history.get("loss", []), "o-", label="train loss")
    axes[1].plot(epochs, history.get("val_loss", []), "o-", label="validation loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def merge_histories(*histories):
    merged = {}
    for history in histories:
        if not history:
            continue
        for key, values in history.items():
            merged.setdefault(key, []).extend(float(v) for v in values)
    return merged
