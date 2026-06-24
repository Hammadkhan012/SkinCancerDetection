import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


IMG_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE


def build_datasets(data_dir: Path, batch_size: int):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Expected dataset/train and dataset/val folders with one subfolder per class."
        )

    # use integer labels (sparse) which work well with class weights
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names


def compute_class_weights_from_dir(train_dir: Path, class_names):
    counts = []
    for c in class_names:
        p = train_dir / c
        if p.exists():
            counts.append(len(list(p.glob('*.jpg')))+len(list(p.glob('*.png'))))
        else:
            counts.append(0)
    # avoid zeros
    counts = np.array(counts, dtype=np.float32)
    counts[counts == 0] = 1.0
    total = counts.sum()
    weights = total / (len(counts) * counts)
    return {int(i): float(w) for i, w in enumerate(weights)}


def build_model(num_classes: int, learning_rate: float, backbone: str = "EfficientNetB3"):
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.12),
        ],
        name="augmentation",
    )

    if backbone == "EfficientNetB3":
        base_model = tf.keras.applications.EfficientNetB3(
            include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3)
        )
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    else:
        base_model = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3)
        )
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = preprocess(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="skin_cancer_detector")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def save_training_plot(history, reports_dir: Path):
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(reports_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def evaluate_model(model, val_ds, class_names, reports_dir: Path):
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        predictions = model.predict(images, verbose=0)
        # labels are integer-encoded
        y_true.extend(labels.numpy().astype(int).tolist())
        y_pred.extend(np.argmax(predictions, axis=1).tolist())

    report = classification_report(y_true, y_pred, target_names=class_names)
    matrix = confusion_matrix(y_true, y_pred)
    (reports_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    (reports_dir / "confusion_matrix.txt").write_text(str(matrix), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train a skin cancer image classifier.")
    parser.add_argument("--data-dir", default="dataset", type=Path)
    parser.add_argument("--model-path", default="models/skin_cancer_model.keras", type=Path)
    parser.add_argument("--reports-dir", default="reports", type=Path)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--backbone", default="EfficientNetB3", choices=["EfficientNetB3","MobileNetV2"])
    parser.add_argument("--fine-tune-epochs", default=8, type=int)
    parser.add_argument("--unfreeze-layers", default=30, type=int)
    args = parser.parse_args()

    train_ds, val_ds, class_names = build_datasets(args.data_dir, args.batch_size)
    model = build_model(len(class_names), args.learning_rate, backbone=args.backbone)

    # compute simple class weights from the training folder to mitigate imbalance
    class_weights = compute_class_weights_from_dir(args.data_dir / 'train', class_names)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            args.model_path,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=6,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=3, min_lr=1e-7),
    ]

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # fine-tune: unfreeze some top layers and continue training
    base = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name.startswith('efficientnet'):
            base = layer
            break
    if base is None:
        # try to find MobileNet backbone
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model) and layer.name.startswith('mobilenetv2'):
                base = layer

    if base is not None:
        base.trainable = True
        # freeze the initial layers, unfreeze the final `unfreeze_layers`
        for l in base.layers[:-args.unfreeze_layers]:
            l.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        )

        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            class_weight=class_weights,
        )

    model.save(args.model_path)
    (args.model_path.parent / "class_names.txt").write_text(
        "\n".join(class_names),
        encoding="utf-8",
    )
    save_training_plot(history, args.reports_dir / "figures")
    evaluate_model(model, val_ds, class_names, args.reports_dir)
    print(f"Model saved to {args.model_path}")
    print(f"Classes: {', '.join(class_names)}")


if __name__ == "__main__":
    main()
