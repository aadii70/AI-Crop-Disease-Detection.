"""Train a crop disease classification model.

Usage (from the project root):
    python -m training.train --architecture mobilenet --epochs 5 --fine-tune-epochs 2
    python -m training.train --architecture cnn --epochs 10
    python -m training.train --architecture efficientnet --epochs 5 --fine-tune-epochs 2

The script:
  1. Loads dataset/train, dataset/validation and dataset/test.
  2. Trains the classification head with the backbone frozen (transfer learning).
  3. Optionally unfreezes the last layers of the backbone and fine-tunes with a
     lower learning rate.
  4. Saves the model, class names, history, training curves and a metrics summary
     to models/<architecture>_model/ and reports/figures/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from training import data as data_utils
from training import models as model_utils
from training import utils

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a crop disease model")
    parser.add_argument("--architecture", choices=model_utils.ARCHITECTURES, default="mobilenet")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "dataset"), help="Folder with train/validation/test")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs for head training (backbone frozen)")
    parser.add_argument("--fine-tune-epochs", type=int, default=2, help="Epochs for fine-tuning (0 to skip)")
    parser.add_argument("--fine-tune-layers", type=int, default=20, help="Last backbone layers to unfreeze")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=None, help="Default: 0.3 for cnn, 0.2 for transfer models")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto)")
    parser.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    parser.add_argument("--output-dir", default=None, help="Default: models/<architecture>_model")
    return parser.parse_args(argv)


def _resolve_paths(args):
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_MODEL_ROOT / f"{args.architecture}_model"
    report_dir = DEFAULT_REPORTS_DIR / args.architecture
    return output_dir, report_dir


def train_model(args):
    import tensorflow as tf

    utils.set_seed(args.seed)
    utils.configure_tf_threads(args.threads)

    architecture = args.architecture
    dropout = args.dropout if args.dropout is not None else (0.3 if architecture == "cnn" else 0.2)
    output_dir, report_dir = _resolve_paths(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] architecture={architecture} data_dir={args.data_dir}", flush=True)
    train_ds, val_ds, test_ds, class_names = data_utils.make_datasets(
        args.data_dir, img_size=args.img_size, batch_size=args.batch_size, seed=args.seed
    )
    num_classes = len(class_names)
    print(f"[train] classes={num_classes}", flush=True)

    weights = "imagenet" if args.weights == "imagenet" else None
    input_shape = (args.img_size, args.img_size, 3)
    model = model_utils.build_model(architecture, num_classes, input_shape, dropout=dropout, weights=weights)

    callbacks_head = [
        tf.keras.callbacks.ModelCheckpoint(
            str(output_dir / "best_head.weights.h5"), monitor="val_accuracy", save_best_only=True, save_weights_only=True, verbose=0
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=args.patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log_head.csv")),
    ]

    histories = []
    timings = {}

    # ------------------------------------------------------------------
    # Stage 1: train the head. For transfer models the backbone is frozen.
    # ------------------------------------------------------------------
    if architecture != "cnn":
        model_utils.freeze_backbone(model)
    model_utils.compile_model(model, args.learning_rate)

    t0 = time.time()
    history_head = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks_head, verbose=2
    )
    timings["head_training_seconds"] = round(time.time() - t0, 1)
    histories.append(history_head.history)

    # ------------------------------------------------------------------
    # Stage 2: fine-tune the last backbone layers (transfer models only).
    # ------------------------------------------------------------------
    if architecture != "cnn" and args.fine_tune_epochs > 0 and args.weights == "imagenet":
        print(f"[train] fine-tuning last {args.fine_tune_layers} backbone layers", flush=True)
        model_utils.unfreeze_backbone(model, args.fine_tune_layers)
        model_utils.compile_model(model, args.fine_tune_learning_rate)

        callbacks_ft = [
            tf.keras.callbacks.ModelCheckpoint(
                str(output_dir / "best_finetune.weights.h5"), monitor="val_accuracy", save_best_only=True, save_weights_only=True, verbose=0
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=args.patience, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.CSVLogger(str(output_dir / "training_log_finetune.csv")),
        ]
        t0 = time.time()
        history_ft = model.fit(
            train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=callbacks_ft, verbose=2
        )
        timings["fine_tune_seconds"] = round(time.time() - t0, 1)
        histories.append(history_ft.history)

    history = utils.merge_histories(*histories)

    # ------------------------------------------------------------------
    # Final evaluation on the held-out test split.
    # ------------------------------------------------------------------
    t0 = time.time()
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    timings["test_evaluation_seconds"] = round(time.time() - t0, 1)

    best_val_accuracy = max(history.get("val_accuracy", [0.0]))
    best_val_loss = min(history.get("val_loss", [0.0]))

    model_path = output_dir / "model.keras"
    model.save(model_path)
    data_utils.save_class_names(class_names, output_dir / "class_names.json", DEFAULT_MODEL_ROOT / "class_names.json")

    history_path = output_dir / "training_history.json"
    utils.write_json(history, history_path)
    utils.plot_training_curves(history, output_dir / "training_curves.png", title=f"{architecture} training history")
    utils.plot_training_curves(
        history, DEFAULT_REPORTS_DIR / "figures" / f"{architecture}_training_curves.png", title=f"{architecture} training history"
    )

    metrics = {
        "architecture": architecture,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "num_classes": num_classes,
        "input_shape": list(input_shape),
        "trainable_parameters": model_utils.count_parameters(model),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "best_val_accuracy": float(best_val_accuracy),
        "best_val_loss": float(best_val_loss),
        "epochs_run": len(history.get("accuracy", [])),
        "timings_seconds": timings,
        "config": {
            "epochs": args.epochs,
            "fine_tune_epochs": args.fine_tune_epochs,
            "fine_tune_layers": args.fine_tune_layers,
            "batch_size": args.batch_size,
            "img_size": args.img_size,
            "learning_rate": args.learning_rate,
            "fine_tune_learning_rate": args.fine_tune_learning_rate,
            "dropout": dropout,
            "seed": args.seed,
            "weights": args.weights,
            "class_names": class_names,
        },
    }
    utils.write_json(metrics, output_dir / "metrics.json")
    utils.write_json(metrics, report_dir / "train_summary.json")

    print(
        f"[train] done: {architecture} best_val_acc={best_val_accuracy:.4f} "
        f"test_acc={test_accuracy:.4f} test_loss={test_loss:.4f}",
        flush=True,
    )
    return metrics


def main(argv=None):
    args = parse_args(argv)
    train_model(args)


if __name__ == "__main__":
    main()
