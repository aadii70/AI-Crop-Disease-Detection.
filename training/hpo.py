"""Small random hyperparameter search for the transfer-learning models.

It samples learning rate, dropout and the number of fine-tuned layers, runs a
short training for each configuration, and writes the results to
reports/hpo/hpo_results.json. This is intentionally lightweight so it can run
on a CPU-only laptop.

Usage:
    python -m training.hpo --architecture mobilenet --trials 3 --epochs 2 --fine-tune-epochs 1
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from training import train as train_module
from training import utils

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports" / "hpo"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Random hyperparameter search")
    parser.add_argument("--architecture", choices=("cnn", "mobilenet", "efficientnet"), default="mobilenet")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--fine-tune-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "dataset"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    results = []
    for trial in range(1, args.trials + 1):
        config = {
            "learning_rate": random.choice([3e-4, 1e-3, 3e-3]),
            "fine_tune_learning_rate": random.choice([3e-5, 1e-4, 3e-4]),
            "dropout": random.choice([0.2, 0.3, 0.4]),
            "fine_tune_layers": random.choice([10, 20, 40]),
        }
        out_dir = REPORTS_DIR / "trials" / f"{args.architecture}_trial_{trial}"
        print(f"[hpo] trial {trial}/{args.trials}: {config}", flush=True)
        run_args = argparse.Namespace(
            architecture=args.architecture,
            data_dir=args.data_dir,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs if args.architecture != "cnn" else 0,
            fine_tune_layers=config["fine_tune_layers"],
            batch_size=args.batch_size,
            img_size=args.img_size,
            learning_rate=config["learning_rate"],
            fine_tune_learning_rate=config["fine_tune_learning_rate"],
            dropout=config["dropout"],
            patience=2,
            seed=args.seed,
            threads=0,
            weights="imagenet",
            output_dir=str(out_dir),
        )
        metrics = train_module.train_model(run_args)
        results.append(
            {
                "trial": trial,
                **config,
                "best_val_accuracy": metrics["best_val_accuracy"],
                "test_accuracy": metrics["test_accuracy"],
            }
        )
        utils.write_json(results, REPORTS_DIR / "hpo_results.json")

    best = max(results, key=lambda r: r["best_val_accuracy"])
    utils.write_json({"architecture": args.architecture, "best": best, "trials": results}, REPORTS_DIR / "hpo_results.json")
    print(f"[hpo] best trial: {best}")


if __name__ == "__main__":
    main()
