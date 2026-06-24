import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


IMG_SIZE = (224, 224)
CANCER_RISK_CLASSES = {"mel", "bcc", "akiec"}
NON_CANCER_CLASSES = {"nv", "bkl", "df", "vasc"}


def load_class_names(model_dir: Path):
    class_file = model_dir / "class_names.txt"
    if class_file.exists():
        return [line.strip() for line in class_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return None


def prepare_image(image: Image.Image):
    image = image.convert("RGB").resize(IMG_SIZE)
    array = tf.keras.utils.img_to_array(image)
    return np.expand_dims(array, axis=0)


def predict_image(image_path: str | Path, model_path: str | Path = "models/skin_cancer_model.keras"):
    model_path = Path(model_path)
    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names(model_path.parent)

    image = Image.open(image_path)
    batch = prepare_image(image)
    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))

    label = class_names[index] if class_names else f"class_{index}"
    probability_map = {
        class_names[i] if class_names else f"class_{i}": float(score)
        for i, score in enumerate(probabilities)
    }
    cancer_probability = sum(probability_map.get(name, 0.0) for name in CANCER_RISK_CLASSES)
    non_cancer_probability = sum(probability_map.get(name, 0.0) for name in NON_CANCER_CLASSES)

    return {
        "label": label,
        "confidence": float(probabilities[index]),
        "cancer_probability": cancer_probability,
        "non_cancer_probability": non_cancer_probability,
        "probabilities": probability_map,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict skin lesion class from an image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model-path", default="models/skin_cancer_model.keras", type=Path)
    args = parser.parse_args()

    result = predict_image(args.image, args.model_path)
    print(f"Prediction: {result['label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Cancer-risk chance: {result['cancer_probability']:.2%}")
    print(f"Non-cancer chance: {result['non_cancer_probability']:.2%}")
    print("All class probabilities:")
    for label, score in result["probabilities"].items():
        print(f"  {label}: {score:.2%}")


if __name__ == "__main__":
    main()
