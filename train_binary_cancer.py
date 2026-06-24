import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve


IMG_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE
CANCER_RISK_CLASSES = {"akiec", "bcc", "mel"}
NON_CANCER_CLASSES = {"bkl", "df", "nv", "vasc"}


def prepare_binary_dataset(source_dir: Path, binary_dir: Path):
    for split in ["train", "val", "test"]:
        for target_class in ["cancer_risk", "non_cancer"]:
            target_dir = binary_dir / split / target_class
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)

        split_dir = source_dir / split
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            if class_dir.name in CANCER_RISK_CLASSES:
                target = "cancer_risk"
            elif class_dir.name in NON_CANCER_CLASSES:
                target = "non_cancer"
            else:
                continue

            for image_path in class_dir.glob("*.*"):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                output_path = binary_dir / split / target / f"{class_dir.name}_{image_path.name}"
                shutil.copy2(image_path, output_path)


def build_datasets(data_dir: Path, batch_size: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="binary",
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="binary",
        shuffle=False,
    )
    class_names = train_ds.class_names
    return train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE), class_names


def compute_class_weights(data_dir: Path, class_names):
    counts = []
    for class_name in class_names:
        class_dir = data_dir / "train" / class_name
        count = sum(1 for path in class_dir.glob("*.*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        counts.append(max(count, 1))
    counts = np.array(counts, dtype=np.float32)
    total = counts.sum()
    weights = total / (len(counts) * counts)
    return {index: float(weight) for index, weight in enumerate(weights)}


def build_model(learning_rate: float):
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="binary_skin_cancer_risk_model")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Recall(name="cancer_recall"),
            tf.keras.metrics.Precision(name="cancer_precision"),
        ],
    )
    return model


def evaluate(model, val_ds, class_names, reports_dir: Path):
    y_true = []
    y_score = []
    for images, labels in val_ds:
        scores = model.predict(images, verbose=0).reshape(-1)
        y_score.extend(scores.tolist())
        y_true.extend(labels.numpy().reshape(-1).astype(int).tolist())

    positive_index = class_names.index("cancer_risk")
    if positive_index == 0:
        y_score = [1.0 - score for score in y_score]

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=positive_index)
    auc_score = roc_auc_score([1 if y == positive_index else 0 for y in y_true], y_score)
    valid = np.where(tpr >= 0.90)[0]
    best_index = valid[np.argmax(1 - fpr[valid])] if len(valid) else int(np.argmax(tpr - fpr))
    threshold = float(thresholds[best_index])
    y_pred = [positive_index if score >= threshold else 1 - positive_index for score in y_score]

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "binary_threshold.txt").write_text(str(threshold), encoding="utf-8")
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred)
    (reports_dir / "binary_classification_report.txt").write_text(report, encoding="utf-8")
    (reports_dir / "binary_confusion_matrix.txt").write_text(str(matrix), encoding="utf-8")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("Cancer Recall / Sensitivity")
    plt.title("Binary Cancer-risk ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "binary_roc_curve.png", dpi=160)
    plt.close()

    print(f"Binary AUC: {auc_score:.4f}")
    print(f"Selected threshold: {threshold:.4f}")
    print(report)


def main():
    parser = argparse.ArgumentParser(description="Train a binary cancer-risk model.")
    parser.add_argument("--source-dir", default="dataset", type=Path)
    parser.add_argument("--binary-dir", default="dataset_binary", type=Path)
    parser.add_argument("--model-path", default="models/cancer_binary_model.keras", type=Path)
    parser.add_argument("--reports-dir", default="reports", type=Path)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()

    if args.prepare or not args.binary_dir.exists():
        prepare_binary_dataset(args.source_dir, args.binary_dir)

    train_ds, val_ds, class_names = build_datasets(args.binary_dir, args.batch_size)
    class_weight = compute_class_weights(args.binary_dir, class_names)
    print(f"Class names: {class_names}")
    print(f"Class weights: {class_weight}")

    model = build_model(args.learning_rate)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.model_path, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )
    model.save(args.model_path)
    (args.model_path.parent / "binary_class_names.txt").write_text("\n".join(class_names), encoding="utf-8")
    evaluate(model, val_ds, class_names, args.reports_dir)


if __name__ == "__main__":
    main()
