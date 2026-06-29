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
    "akiec": ("Actinic keratosis / intraepithelial carcinoma", "Cancer-risk or pre-cancer related"),
    "bcc": ("Basal cell carcinoma", "Cancer-risk"),
    "bkl": ("Benign keratosis-like lesion", "Usually non-cancer"),
    "df": ("Dermatofibroma", "Usually non-cancer"),
    "mel": ("Melanoma", "Cancer-risk"),
    "nv": ("Melanocytic nevus", "Usually non-cancer mole"),
    "vasc": ("Vascular lesion", "Usually non-cancer"),
}


@st.cache_resource
def load_multiclass_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_binary_model():
    if BINARY_MODEL_PATH.exists():
        return tf.keras.models.load_model(BINARY_MODEL_PATH)
    return None


def read_lines(path):
    if not path.exists():
        return None
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_threshold():
    if BINARY_THRESHOLD_PATH.exists():
        try:
            return float(BINARY_THRESHOLD_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    return 0.5


def prepare_for_loaded_model(image, model):
    shape = model.input_shape
    height = int(shape[1] or 224)
    width = int(shape[2] or 224)
    resized = image.convert("RGB").resize((width, height))
    array = tf.keras.utils.img_to_array(resized)
    return np.expand_dims(array, axis=0)


def predict_binary_probability(image):
    model = load_binary_model()
    if model is None:
        return None
    raw = float(np.asarray(model.predict(prepare_for_loaded_model(image, model), verbose=0)).reshape(-1)[0])
    names = read_lines(BINARY_CLASS_NAMES_PATH)
    if names and names[0] == "cancer_risk":
        return 1.0 - raw
    return raw


def image_quality(image):
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    notes = []
    if min(rgb.size) < 224:
        notes.append("Resolution is low.")
    if gray.mean() < 45:
        notes.append("Image is too dark.")
    if gray.mean() > 220:
        notes.append("Image is overexposed.")
    if gray.std() < 25:
        notes.append("Image contrast is low.")
    if not notes:
        notes.append("Basic image quality checks passed.")
    return rgb.size, float(gray.mean()), float(gray.std()), notes


def abcde_result(a, b, c, d, e):
    score = sum([a, b, c, d, e])
    if score >= 4:
        return score, "High visual warning signs"
    if score >= 2:
        return score, "Moderate visual warning signs"
    if score == 1:
        return score, "One visual warning sign"
    return score, "No selected ABCDE warning signs"


def summary_text(label, confidence, cancer_probability, status, source, abcde):
    meaning, interpretation = CLASS_INFO.get(label, (label, "Unknown"))
    risk_value = "Unavailable" if cancer_probability is None else f"{cancer_probability:.2%}"
    return "\n".join(
        [
            "Skin Cancer Detection Project - Prediction Summary",
            f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
            "",
            f"Predicted lesion class: {label}",
            f"Class meaning: {meaning}",
            f"Class interpretation: {interpretation}",
            f"Multiclass confidence: {confidence:.2%}",
            f"Cancer-risk estimate: {risk_value}",
            f"Decision: {status}",
            f"Risk source: {source}",
            f"ABCDE checklist: {abcde}",
            "",
            "This is an educational model, not a medical diagnosis.",
        ]
    )


st.set_page_config(page_title="Skin Cancer Detection", layout="wide")
st.title("Skin Cancer Detection")
st.caption("Clinical-photo safety checks with optional binary cancer-risk model and lesion-class support.")

with st.sidebar:
    st.header("Model Status")
    st.write(f"7-class model: {'Available' if MODEL_PATH.exists() else 'Missing'}")
    st.write(f"Clinical binary model: {'Available' if BINARY_MODEL_PATH.exists() else 'Not trained yet'}")
    st.warning("Educational screening support only. Do not use this result as a diagnosis.")

image_type = st.radio(
    "Image type",
    ["Clinical / phone photograph", "Dermoscopic close-up"],
    horizontal=True,
)
uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg", "jpeg", "png"])

if not MODEL_PATH.exists():
    st.error("The 7-class model is missing from models/skin_cancer_model.keras.")
elif uploaded_file:
    image = Image.open(uploaded_file)
    multiclass_model = load_multiclass_model()
    class_names = read_lines(CLASS_NAMES_PATH) or [f"class_{i}" for i in range(7)]
    probabilities = np.asarray(multiclass_model.predict(prepare_image(image), verbose=0)[0], dtype=float)
    order = np.argsort(probabilities)[::-1]
    best_index = int(order[0])
    label = class_names[best_index]
    confidence = float(probabilities[best_index])
    margin = float(probabilities[order[0]] - probabilities[order[1]])

    binary_probability = predict_binary_probability(image)
    clinical_without_binary = image_type.startswith("Clinical") and binary_probability is None
    uncertain_multiclass = confidence < 0.55 or margin < 0.15

    if binary_probability is not None:
        cancer_probability = binary_probability
        source = "Binary clinical cancer-risk model"
        threshold = load_threshold()
        near_threshold = abs(cancer_probability - threshold) < 0.10
        inconclusive = near_threshold
    else:
        source = "7-class dermoscopy mapping (not reliable for clinical photos)"
        mapped_probability = sum(
            float(probabilities[class_names.index(name)])
            for name in CANCER_RISK_CLASSES
            if name in class_names
        )
        cancer_probability = None if clinical_without_binary else mapped_probability
        inconclusive = clinical_without_binary or uncertain_multiclass

    if inconclusive:
        decision = "Inconclusive - medical review needed"
        decision_kind = "warning"
    elif cancer_probability is not None and cancer_probability >= load_threshold():
        decision = "Cancer-risk signal detected - dermatologist review recommended"
        decision_kind = "error"
    else:
        decision = "Lower-risk model signal - not a medical clearance"
        decision_kind = "success"

    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        st.image(image, caption="Uploaded image", use_container_width=True)
        size, brightness, contrast, notes = image_quality(image)
        q1, q2, q3 = st.columns(3)
        q1.metric("Resolution", f"{size[0]} x {size[1]}")
        q2.metric("Brightness", f"{brightness:.1f}")
        q3.metric("Contrast", f"{contrast:.1f}")
        for note in notes:
            st.write(f"- {note}")

    with right:
        st.subheader("Result")
        if decision_kind == "error":
            st.error(decision)
        elif decision_kind == "warning":
            st.warning(decision)
        else:
            st.success(decision)

        meaning, interpretation = CLASS_INFO.get(label, (label, "Unknown"))
        st.write(f"**Lesion-class support:** `{label}` - {meaning}")
        st.write(f"**Interpretation:** {interpretation}")

        m1, m2 = st.columns(2)
        m1.metric("Class confidence", f"{confidence:.2%}")
        m2.metric(
            "Cancer-risk estimate",
            "Unavailable" if cancer_probability is None else f"{cancer_probability:.2%}",
        )
        st.caption(f"Risk source: {source}")

        if clinical_without_binary:
            st.error(
                "This is a clinical/phone photograph, but the clinical binary model is not installed. "
                "The old HAM10000 dermoscopy model cannot safely decide cancer vs non-cancer for this image."
            )
        elif uncertain_multiclass:
            st.warning("The lesion-class model is uncertain; do not interpret its top class as a diagnosis.")

    overview, probabilities_tab, abcde_tab, report_tab = st.tabs(
        ["Overview", "Probabilities", "ABCDE Check", "Download Report"]
    )

    a = st.session_state.get("abcde_asymmetry", False)
    b = st.session_state.get("abcde_border", False)
    c = st.session_state.get("abcde_color", False)
    d = st.session_state.get("abcde_diameter", False)
    e = st.session_state.get("abcde_evolving", False)
    abcde_score, abcde_label = abcde_result(a, b, c, d, e)

    with overview:
        st.write(
            "Clinical photographs and dermoscopic images are different domains. "
            "The primary cancer-risk result should come from a model trained on clinical photographs."
        )
        st.info("Low model probability never proves that cancer is absent.")

    with probabilities_tab:
        frame = pd.DataFrame(
            {
                "Class": class_names,
                "Probability": probabilities,
                "Category": [
                    "Cancer-risk" if name in CANCER_RISK_CLASSES else "Usually non-cancer"
                    for name in class_names
                ],
            }
        ).sort_values("Probability", ascending=False)
        display = frame.copy()
        display["Probability"] = display["Probability"].map(lambda value: f"{value:.2%}")
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.bar_chart(frame, x="Class", y="Probability", color="Category")

    with abcde_tab:
        c1, c2 = st.columns(2)
        with c1:
            a = st.checkbox("A - Asymmetry", key="abcde_asymmetry")
            b = st.checkbox("B - Irregular border", key="abcde_border")
            c = st.checkbox("C - Multiple colors", key="abcde_color")
        with c2:
            d = st.checkbox("D - Diameter above 6 mm", key="abcde_diameter")
            e = st.checkbox("E - Evolving or changing", key="abcde_evolving")
        abcde_score, abcde_label = abcde_result(a, b, c, d, e)
        st.metric("ABCDE score", f"{abcde_score}/5")
        st.write(abcde_label)
        st.warning("ABCDE is an awareness checklist, not a diagnosis.")

    with report_tab:
        report = summary_text(label, confidence, cancer_probability, decision, source, abcde_label)
        st.download_button(
            "Download prediction summary",
            data=report,
            file_name="skin_cancer_prediction_summary.txt",
            mime="text/plain",
        )
else:
    st.write("Upload an image to begin.")
