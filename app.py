from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from predict import prepare_image


MODEL_PATH = Path("models/skin_cancer_model.keras")
CLASS_NAMES_PATH = Path("models/class_names.txt")
BINARY_MODEL_PATH = Path("models/cancer_binary_model.keras")
BINARY_CLASS_NAMES_PATH = Path("models/binary_class_names.txt")
BINARY_THRESHOLD_PATH = Path("reports/binary_threshold.txt")

CANCER_RISK_CLASSES = {"mel", "bcc", "akiec"}
NON_CANCER_CLASSES = {"nv", "bkl", "df", "vasc"}

CLASS_INFO = {
    "akiec": {
        "name": "Actinic keratoses / intraepithelial carcinoma",
        "status": "Cancer-risk / pre-cancer related",
        "summary": "A potentially serious class that should be treated as higher risk in this project.",
    },
    "bcc": {
        "name": "Basal cell carcinoma",
        "status": "Cancer-risk",
        "summary": "A common type of skin cancer. A dermatologist should confirm any suspicious lesion.",
    },
    "bkl": {
        "name": "Benign keratosis-like lesion",
        "status": "Usually non-cancer",
        "summary": "Usually benign, but visual similarity with other classes can still confuse a model.",
    },
    "df": {
        "name": "Dermatofibroma",
        "status": "Usually non-cancer",
        "summary": "Usually benign. The current model has limited performance for this smaller class.",
    },
    "mel": {
        "name": "Melanoma",
        "status": "Cancer-risk",
        "summary": "A dangerous skin cancer class. Any possible melanoma prediction needs medical review.",
    },
    "nv": {
        "name": "Melanocytic nevus",
        "status": "Usually non-cancer / mole",
        "summary": "Usually a benign mole. nv does not normally mean skin cancer.",
    },
    "vasc": {
        "name": "Vascular lesion",
        "status": "Usually non-cancer",
        "summary": "Usually benign vascular lesion, but medical confirmation is still recommended.",
    },
}


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_binary_model():
    if BINARY_MODEL_PATH.exists():
        return tf.keras.models.load_model(BINARY_MODEL_PATH)
    return None


def load_binary_class_names():
    if BINARY_CLASS_NAMES_PATH.exists():
        return [
            line.strip()
            for line in BINARY_CLASS_NAMES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return None


def load_binary_threshold():
    if BINARY_THRESHOLD_PATH.exists():
        try:
            return float(BINARY_THRESHOLD_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            return 0.5
    return 0.5


def predict_binary_cancer_probability(image):
    binary_model = load_binary_model()
    if binary_model is None:
        return None

    raw_score = float(binary_model.predict(prepare_image(image), verbose=0)[0][0])
    binary_class_names = load_binary_class_names()

    # Local binary model uses folder labels. If class 0 is cancer_risk, sigmoid output is non_cancer.
    if binary_class_names and binary_class_names[0] == "cancer_risk":
        return 1.0 - raw_score
    return raw_score


def load_class_names():
    if CLASS_NAMES_PATH.exists():
        return [
            line.strip()
            for line in CLASS_NAMES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return None


def get_risk_category(cancer_probability: float):
    if cancer_probability >= 0.65:
        return "High cancer-risk signal", "high"
    if cancer_probability >= 0.35:
        return "Moderate cancer-risk signal", "moderate"
    return "Low cancer-risk signal", "low"


def get_quality_metrics(image: Image.Image):
    rgb = image.convert("RGB")
    width, height = rgb.size
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())

    notes = []
    if width < 224 or height < 224:
        notes.append("Image resolution is low; use a clearer close-up image if possible.")
    if brightness < 45:
        notes.append("Image looks dark; better lighting may improve prediction reliability.")
    if brightness > 220:
        notes.append("Image looks overexposed; avoid flash glare if possible.")
    if contrast < 25:
        notes.append("Image contrast is low; lesion borders may be hard to analyze.")
    if not notes:
        notes.append("Image quality looks acceptable for model input.")

    return {
        "width": width,
        "height": height,
        "brightness": brightness,
        "contrast": contrast,
        "notes": notes,
    }


def abcde_score(asymmetry, border, color, diameter, evolving):
    checks = {
        "Asymmetry": asymmetry,
        "Border irregularity": border,
        "Color variation": color,
        "Diameter above 6 mm": diameter,
        "Evolution/change": evolving,
    }
    score = sum(1 for value in checks.values() if value)
    if score >= 4:
        level = "High visual warning signs"
    elif score >= 2:
        level = "Moderate visual warning signs"
    elif score == 1:
        level = "Low visual warning signs"
    else:
        level = "No selected ABCDE warning signs"
    return score, level, checks


def make_summary_text(label, confidence, cancer_probability, non_cancer_probability, risk_category, abcde_level):
    info = CLASS_INFO.get(label, {})
    lines = [
        "Skin Cancer Detection Project - Prediction Summary",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"Predicted class: {label}",
        f"Class meaning: {info.get('name', label)}",
        f"Class interpretation: {info.get('status', 'Unknown')}",
        f"Model confidence for predicted class: {confidence:.2%}",
        f"Estimated cancer-risk probability: {cancer_probability:.2%}",
        f"Estimated non-cancer probability: {non_cancer_probability:.2%}",
        f"Risk category: {risk_category}",
        f"ABCDE checklist result: {abcde_level}",
        "",
        "Disclaimer: This is an educational ML project, not a medical diagnosis.",
    ]
    return "\n".join(lines)


st.set_page_config(page_title="Skin Cancer Detection", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container {max-width: 1180px; padding-top: 2rem;}
    .risk-card {
        border: 1px solid #d9e2ec;
        border-radius: 8px;
        padding: 16px;
        background: #f8fafc;
    }
    .risk-high {border-left: 6px solid #b42318;}
    .risk-moderate {border-left: 6px solid #b7791f;}
    .risk-low {border-left: 6px solid #1f7a4d;}
    .small-muted {color: #64748b; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Skin Cancer Detection")
st.caption("Advanced ML screening dashboard with multiclass lesion ID and optional binary cancer-risk model.")

with st.sidebar:
    st.header("Project Panel")
    st.write("Model: EfficientNet/MobileNet transfer learning")
    st.write("Dataset: HAM10000")
    st.write("Classes: 7")
    st.write("Input size: 224 x 224")
    st.divider()
    st.subheader("Cancer-risk mapping")
    st.write("Cancer-risk: `mel`, `bcc`, `akiec`")
    st.write("Likely non-cancer: `nv`, `bkl`, `df`, `vasc`")
    st.warning("Educational project only. It cannot replace dermatologist diagnosis.")

uploaded_file = st.file_uploader(
    "Upload a skin lesion image",
    type=["jpg", "jpeg", "png"],
)

if not MODEL_PATH.exists():
    st.info("Train the model first with: `python train.py --epochs 10`")
elif uploaded_file:
    image = Image.open(uploaded_file)
    model = load_model()
    class_names = load_class_names() or [f"class_{i}" for i in range(7)]

    probabilities = model.predict(prepare_image(image), verbose=0)[0]
    probability_map = {
        class_names[i]: float(score)
        for i, score in enumerate(probabilities)
    }

    best_index = int(probabilities.argmax())
    label = class_names[best_index]
    confidence = float(probabilities[best_index])
    binary_cancer_probability = predict_binary_cancer_probability(image)
    if binary_cancer_probability is not None:
        cancer_probability = binary_cancer_probability
        risk_source = "Binary cancer-risk model"
    else:
        cancer_probability = sum(probability_map.get(name, 0.0) for name in CANCER_RISK_CLASSES)
        risk_source = "7-class probability mapping"
    non_cancer_probability = 1.0 - cancer_probability
    risk_category, risk_level = get_risk_category(cancer_probability)
    class_info = CLASS_INFO.get(label, {"name": label, "status": "Unknown", "summary": ""})
    quality = get_quality_metrics(image)

    left, right = st.columns([0.9, 1.1], gap="large")

    with left:
        st.image(image, caption="Uploaded lesion image", use_container_width=True)
        st.subheader("Image Quality Check")
        q1, q2 = st.columns(2)
        q1.metric("Resolution", f"{quality['width']} x {quality['height']}")
        q2.metric("Contrast", f"{quality['contrast']:.1f}")
        st.progress(min(max(quality["brightness"] / 255, 0), 1), text=f"Brightness: {quality['brightness']:.1f}/255")
        for note in quality["notes"]:
            st.write(f"- {note}")

    with right:
        st.subheader("Prediction Result")
        card_class = f"risk-card risk-{risk_level}"
        st.markdown(
            f"""
            <div class="{card_class}">
                <h3 style="margin-top:0;">{risk_category}</h3>
                <p><b>Predicted class:</b> {label} - {class_info['name']}</p>
                <p><b>Class meaning:</b> {class_info['status']}</p>
                <p class="small-muted">{class_info['summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted class confidence", f"{confidence:.2%}")
        m2.metric("Cancer-risk chance", f"{cancer_probability:.2%}")
        m3.metric("Non-cancer chance", f"{non_cancer_probability:.2%}")
        st.caption(f"Risk source: {risk_source}")

        st.write("Cancer-risk probability")
        st.progress(cancer_probability)
        st.write("Non-cancer probability")
        st.progress(non_cancer_probability)

    tab_overview, tab_probabilities, tab_abcde, tab_report = st.tabs(
        ["Overview", "Class Probabilities", "ABCDE Check", "Download Report"]
    )

    with tab_overview:
        st.subheader("How to Read This Result")
        st.write(
            "The model first predicts one of the seven HAM10000 classes. "
            "If a binary cancer-risk model exists, the app uses it. Otherwise it adds probabilities for `mel`, `bcc`, and `akiec` to estimate cancer-risk chance."
        )
        st.info(
            "Example: if `nv` is high, it usually means the model sees the image as a melanocytic nevus, "
            "which is commonly a benign mole. It does not guarantee that the lesion is medically safe."
        )
        st.subheader("Recommended Next Step")
        if cancer_probability >= 0.65:
            st.error("High risk signal: consult a dermatologist as soon as possible.")
        elif cancer_probability >= 0.35:
            st.warning("Moderate risk signal: avoid ignoring the lesion; medical review is recommended.")
        else:
            st.success("Low risk signal: still monitor changes and consult a doctor if symptoms or changes appear.")

    with tab_probabilities:
        scores = pd.DataFrame(
            {
                "Class": list(probability_map.keys()),
                "Probability": list(probability_map.values()),
                "Category": [
                    "Cancer-risk" if label_name in CANCER_RISK_CLASSES else "Likely non-cancer"
                    for label_name in probability_map
                ],
            }
        ).sort_values("Probability", ascending=False)

        top_three = scores.head(3).copy()
        top_three["Probability"] = top_three["Probability"].map(lambda value: f"{value:.2%}")
        st.write("Top 3 possible classes")
        st.dataframe(top_three, use_container_width=True, hide_index=True)
        st.bar_chart(scores, x="Class", y="Probability", color="Category")

        st.write("Full probability table")
        display_scores = scores.copy()
        display_scores["Probability"] = display_scores["Probability"].map(lambda value: f"{value:.2%}")
        st.dataframe(display_scores, use_container_width=True, hide_index=True)

    with tab_abcde:
        st.subheader("ABCDE Visual Checklist")
        st.write("Use this checklist as a project feature for awareness. It is not a diagnosis.")
        c1, c2 = st.columns(2)
        with c1:
            asymmetry = st.checkbox("A - Asymmetry")
            border = st.checkbox("B - Irregular border")
            color = st.checkbox("C - Multiple colors")
        with c2:
            diameter = st.checkbox("D - Diameter above 6 mm")
            evolving = st.checkbox("E - Evolving or changing")
        score, abcde_level, checks = abcde_score(asymmetry, border, color, diameter, evolving)
        st.metric("ABCDE score", f"{score}/5")
        if score >= 4:
            st.error(abcde_level)
        elif score >= 2:
            st.warning(abcde_level)
        else:
            st.success(abcde_level)
        st.write(
            "For a stronger project explanation, say the ML model gives image-based probability, "
            "while ABCDE adds a simple human-observed warning-sign layer."
        )

    with tab_report:
        summary_text = make_summary_text(
            label,
            confidence,
            cancer_probability,
            non_cancer_probability,
            risk_category,
            abcde_level,
        )
        st.download_button(
            "Download prediction summary",
            data=summary_text,
            file_name="skin_cancer_prediction_summary.txt",
            mime="text/plain",
        )
        st.write("Saved model file:")
        st.code(str(MODEL_PATH))
        st.write("Training result:")
        st.write("Original 7-class model: Validation accuracy 74.32% | Validation AUC 95.36%")
        if BINARY_MODEL_PATH.exists():
            st.success("Binary cancer-risk model found and used for cancer-risk chance.")
        else:
            st.warning("Binary cancer-risk model not found yet. Train it with train_binary_cancer.py or Colab for better cancer-risk detection.")

else:
    st.write("Upload an image to view prediction, cancer-risk chance, image quality, and ABCDE checklist.")

