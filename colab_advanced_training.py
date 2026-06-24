# Advanced Skin Cancer Binary Classification for Google Colab
#
# Copy this file into Google Colab or paste it into a notebook cell-by-cell.
# It trains a stronger cancer-risk vs non-cancer model on GPU.

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

try:
    from google.colab import files

    if not Path("/root/.kaggle/kaggle.json").exists():
        uploaded = files.upload()
        os.makedirs("/root/.kaggle", exist_ok=True)
        if "kaggle.json" in uploaded:
            os.system("cp kaggle.json /root/.kaggle/kaggle.json")
            os.system("chmod 600 /root/.kaggle/kaggle.json")
except Exception:
    pass

os.system("pip -q install kaggle")
os.makedirs("/content/data", exist_ok=True)
os.system("kaggle datasets download -d cdeotte/jpeg-melanoma-384x384 -p /content/data --unzip")

DATA_ROOT = Path("/content/data")
df = pd.read_csv(DATA_ROOT / "train.csv")

image_dirs = [DATA_ROOT / "train", DATA_ROOT / "jpeg-melanoma-384x384" / "train"]
IMAGE_DIR = next(path for path in image_dirs if path.exists())
df["image_path"] = df["image_name"].apply(lambda name: str(IMAGE_DIR / f"{name}.jpg"))
df = df[df["image_path"].apply(lambda path: Path(path).exists())].reset_index(drop=True)

print(df["target"].value_counts())
print("Images:", len(df))

from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.utils.class_weight import compute_class_weight

if "patient_id" in df.columns:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, val_idx = next(splitter.split(df, groups=df["patient_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
else:
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["target"])

print("Train:", train_df["target"].value_counts().to_dict())
print("Val:", val_df["target"].value_counts().to_dict())

IMG_SIZE = 384
BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE


def decode_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    return image, tf.cast(label, tf.float32)


def make_dataset(frame, training=False):
    ds = tf.data.Dataset.from_tensor_slices((frame["image_path"].values, frame["target"].values))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(decode_image, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)


train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)

weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=train_df["target"].values)
class_weight = {0: float(weights[0]), 1: float(weights[1])}
print("Class weights:", class_weight)

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
    ]
)

base_model = tf.keras.applications.EfficientNetV2B2(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augmentation(inputs)
x = tf.keras.applications.efficientnet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.4)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="cancer_probability")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Recall(name="sensitivity"),
        tf.keras.metrics.Precision(name="precision"),
    ],
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint("/content/cancer_binary_model_stage1.keras", monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2),
]

history1 = model.fit(train_ds, validation_data=val_ds, epochs=10, class_weight=class_weight, callbacks=callbacks)

base_model.trainable = True
for layer in base_model.layers[:-60]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Recall(name="sensitivity"),
        tf.keras.metrics.Precision(name="precision"),
    ],
)

callbacks_ft = [
    tf.keras.callbacks.ModelCheckpoint("/content/cancer_binary_model.keras", monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2),
]

history2 = model.fit(train_ds, validation_data=val_ds, epochs=15, class_weight=class_weight, callbacks=callbacks_ft)

from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("/content/cancer_binary_model.keras")
y_true = val_df["target"].values.astype(int)
y_score = model.predict(val_ds, verbose=1).reshape(-1)

fpr, tpr, thresholds = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

valid = np.where(tpr >= 0.90)[0]
best_index = valid[np.argmax(1 - fpr[valid])] if len(valid) else int(np.argmax(tpr - fpr))
threshold = float(thresholds[best_index])
y_pred = (y_score >= threshold).astype(int)

print("Validation AUC:", roc_auc)
print("Selected threshold:", threshold)
print(classification_report(y_true, y_pred, target_names=["benign", "cancer-risk"]))
print(confusion_matrix(y_true, y_pred))

Path("/content/binary_threshold.txt").write_text(str(threshold))
pd.concat(
    [
        pd.DataFrame(history1.history).assign(stage="head_training"),
        pd.DataFrame(history2.history).assign(stage="fine_tuning"),
    ],
    ignore_index=True,
).to_csv("/content/training_history.csv", index=False)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("Cancer Recall / Sensitivity")
plt.title("ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("/content/roc_curve.png", dpi=160, bbox_inches="tight")
plt.show()

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xticks([0, 1], ["benign", "cancer-risk"])
plt.yticks([0, 1], ["benign", "cancer-risk"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("/content/confusion_matrix.png", dpi=160, bbox_inches="tight")
plt.show()

try:
    files.download("/content/cancer_binary_model.keras")
    files.download("/content/binary_threshold.txt")
    files.download("/content/training_history.csv")
    files.download("/content/roc_curve.png")
    files.download("/content/confusion_matrix.png")
except Exception:
    print("Download files from the Colab file browser.")
