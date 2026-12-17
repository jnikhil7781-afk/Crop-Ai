"""Train and evaluate a rice-leaf disease classifier.

Expected layout:
    dataset/
      Bacterialblight/  *.jpg, *.png, ...
      Brownspot/        *.jpg, *.png, ...
      Leafsmut/         *.jpg, *.png, ...

This script uses a stratified train/validation split and reports held-out
validation metrics. A high score is not guaranteed; use an independent test set
for a trustworthy estimate of real-world accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

IMAGE_SIZE = (224, 224)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42


def collect_images(dataset_dir: Path):
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset folder not found: {dataset_dir.resolve()}")
    class_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise SystemExit(
            "Expected one subfolder per disease class, with labeled images inside. "
            f"Found {len(class_dirs)} class folder(s) in {dataset_dir}."
        )

    class_names = [path.name for path in class_dirs]
    paths, labels = [], []
    for label, class_dir in enumerate(class_dirs):
        class_images = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if len(class_images) < 2:
            raise SystemExit(
                f"Class '{class_dir.name}' has only {len(class_images)} image(s); "
                "at least two are required for a train/validation split."
            )
        paths.extend(str(path.resolve()) for path in class_images)
        labels.extend([label] * len(class_images))

    counts = {name: int(np.sum(np.asarray(labels) == i)) for i, name in enumerate(class_names)}
    print("Class image counts:", json.dumps(counts, ensure_ascii=False))
    return np.asarray(paths), np.asarray(labels, dtype=np.int32), class_names


def make_dataset(paths, labels, batch_size: int, training: bool):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def load_image(path, label):
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
        return tf.cast(image, tf.float32), label

    return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Train the rice-leaf disease classifier")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Class-folder dataset")
    parser.add_argument("--output", type=Path, default=Path("model/crop_model.keras"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs per training phase")
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet",
                        help="ImageNet transfer learning (default) or train from scratch")
    args = parser.parse_args()

    if not 0.1 <= args.validation_fraction <= 0.4:
        raise SystemExit("--validation-fraction must be between 0.10 and 0.40")
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    paths, labels, class_names = collect_images(args.dataset)
    validation_count = int(np.ceil(len(paths) * args.validation_fraction))
    if validation_count < len(class_names) or len(paths) - validation_count < len(class_names):
        raise SystemExit(
            "Not enough images for a stratified holdout split. Add more labeled images "
            "so both train and validation contain every class."
        )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths,
        labels,
        test_size=args.validation_fraction,
        random_state=SEED,
        stratify=labels,
    )
    train_ds = make_dataset(train_paths, train_labels, args.batch_size, training=True)
    val_ds = make_dataset(val_paths, val_labels, args.batch_size, training=False)

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=None if args.weights == "none" else "imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    x = data_augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="rice_leaf_disease_classifier")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        args.output, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
    )
    callbacks = [
        checkpoint,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1
        ),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("Training classification head...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Fine-tune only the final feature layers; keep batch-normalization frozen.
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("Fine-tuning the last MobileNetV2 layers...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Reload the best checkpoint before reporting held-out validation metrics.
    model = tf.keras.models.load_model(args.output)
    loss, accuracy = model.evaluate(val_ds, verbose=0)
    probabilities = model.predict(val_ds, verbose=0)
    predicted = probabilities.argmax(axis=1)
    truth = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
    print(f"Held-out validation loss: {loss:.4f}")
    print(f"Held-out validation accuracy: {accuracy:.4%}")
    print(classification_report(truth, predicted, target_names=class_names, zero_division=0))
    print("Confusion matrix (rows=true class, columns=predicted class):")
    print(confusion_matrix(truth, predicted, labels=range(len(class_names))))

    labels_path = args.output.with_name("class_names.json")
    labels_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    lite_path = args.output.with_suffix(".tflite")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    lite_path.write_bytes(converter.convert())
    print(f"Saved best training model to {args.output.resolve()}")
    print(f"Saved Vercel-friendly inference model to {lite_path.resolve()}")
    print(f"Saved class labels to {labels_path.resolve()}")


if __name__ == "__main__":
    main()
