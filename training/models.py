"""Model architectures for crop disease classification.

Three models are provided and compared:
  * cnn          - a small custom convolutional neural network trained from scratch
  * mobilenet    - MobileNetV2 (ImageNet weights) with a new classification head
  * efficientnet - EfficientNetB0 (ImageNet weights) with a new classification head

Every model accepts float images in the range [0, 255] with shape
(img_size, img_size, 3), so the backend and the training code use the same
preprocessing for all architectures. All layers are standard Keras layers,
which means every saved `.keras` file loads without custom objects.
"""

from __future__ import annotations

import tensorflow as tf

ARCHITECTURES = ("cnn", "mobilenet", "efficientnet")
BACKBONE_LAYER_NAME = "backbone"


def _build_cnn(input_shape, num_classes, dropout):
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        # momentum=0.9 adapts the moving statistics faster. With only ~100 steps
        # per epoch the default 0.99 leaves validation statistics poorly adapted.
        x = tf.keras.layers.BatchNormalization(momentum=0.9)(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="custom_cnn")


def _build_transfer(input_shape, num_classes, dropout, backbone_cls, scale_preprocessing):
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = inputs
    if scale_preprocessing:
        # MobileNetV2 expects pixels in [-1, 1]
        x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale")(x)
        backbone = backbone_cls(input_shape=input_shape, include_top=False, weights="imagenet")
    else:
        # EfficientNetB0 in Keras 3 includes its own Rescaling and Normalization
        # layers, so it expects pixels in [0, 255] like the other models.
        backbone = backbone_cls(input_shape=input_shape, include_top=False, weights="imagenet")
    backbone.name = BACKBONE_LAYER_NAME
    x = backbone(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name=f"{backbone_cls.__name__.lower()}_classifier")


def build_model(architecture, num_classes, input_shape=(224, 224, 3), dropout=0.3, weights="imagenet"):
    """Create an uncompiled model for the given architecture."""
    architecture = architecture.lower()
    if architecture == "cnn":
        return _build_cnn(input_shape, num_classes, dropout)
    if architecture == "mobilenet":
        return _build_transfer(
            input_shape, num_classes, dropout, tf.keras.applications.MobileNetV2, scale_preprocessing=True
        )
    if architecture == "efficientnet":
        return _build_transfer(
            input_shape, num_classes, dropout, tf.keras.applications.EfficientNetB0, scale_preprocessing=False
        )
    raise ValueError(f"Unknown architecture '{architecture}'. Choose from {ARCHITECTURES}.")


def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def freeze_backbone(model):
    """Freeze the pretrained backbone so only the classification head trains."""
    backbone = model.get_layer(BACKBONE_LAYER_NAME)
    backbone.trainable = False
    return model


def unfreeze_backbone(model, last_layers=20):
    """Unfreeze the last `last_layers` layers of the backbone for fine-tuning.

    BatchNormalization layers stay frozen. This is the usual practice for
    small-image transfer learning and keeps the running statistics stable.
    """
    backbone = model.get_layer(BACKBONE_LAYER_NAME)
    backbone.trainable = True
    for layer in backbone.layers[:-last_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return model


def count_parameters(model):
    return int(sum(int(tf.size(w)) for w in model.trainable_weights))
