"""Dataset loading and augmentation helpers.

The dataset directory layout is:

    dataset/
      train/<class_name>/*.jpg
      validation/<class_name>/*.jpg
      test/<class_name>/*.jpg

`train/`, `validation/` and `test/` are built by `scripts/prepare_dataset.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
SPLITS = ("train", "validation", "test")


def get_class_names(data_dir):
    """Return sorted class names and check that all splits share them."""
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"{train_dir} does not exist. Run scripts/prepare_dataset.py first."
        )
    class_names = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not class_names:
        raise ValueError(f"No class folders found in {train_dir}.")
    for split in ("validation", "test"):
        split_dir = data_dir / split
        names = sorted(p.name for p in split_dir.iterdir() if p.is_dir()) if split_dir.is_dir() else []
        missing = sorted(set(class_names) - set(names))
        if missing:
            raise ValueError(f"Split '{split}' is missing class folders: {missing}")
    return class_names


def build_augmenter():
    """Image augmentation layers: flips, rotation, zoom, shift, brightness, contrast."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.12, fill_mode="reflect"),
            tf.keras.layers.RandomZoom(0.12, fill_mode="reflect"),
            tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="reflect"),
            tf.keras.layers.RandomBrightness(0.12, value_range=(0.0, 255.0)),
            tf.keras.layers.RandomContrast(0.12, value_range=(0.0, 255.0)),
        ]
    )


def _load_split(split_dir, class_names, img_size, batch_size, shuffle, seed):
    return tf.keras.utils.image_dataset_from_directory(
        str(split_dir),
        labels="inferred",
        label_mode="int",
        class_names=list(class_names),
        image_size=(img_size, img_size),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        interpolation="bilinear",
    )


def make_datasets(data_dir, img_size=224, batch_size=32, seed=42, augment=True):
    """Build (train_ds, val_ds, test_ds, class_names) with caching and prefetching."""
    data_dir = Path(data_dir)
    class_names = get_class_names(data_dir)

    train_ds = _load_split(data_dir / "train", class_names, img_size, batch_size, True, seed)
    val_ds = _load_split(data_dir / "validation", class_names, img_size, batch_size, False, seed)
    test_ds = _load_split(data_dir / "test", class_names, img_size, batch_size, False, seed)

    if augment:
        augmenter = build_augmenter()

        def augment_batch(images, labels):
            images = augmenter(images, training=True)
            return tf.clip_by_value(images, 0.0, 255.0), labels

        train_ds = train_ds.map(augment_batch, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def save_class_names(class_names, *paths):
    for path in paths:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(list(class_names), indent=2, ensure_ascii=False), encoding="utf-8")


def load_class_names(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
