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
LOWER_RISK_CLASSES = {"nv", "bkl", "df", "vasc"}

CLASS_INFO = {
    "akiec": {
        "name": "Actinic keratosis / intraepithelial carcinoma",
        "group": "Higher-risk lesion group",
        "note": "This class may be pre-cancer related and should be reviewed medically.",
    },
    "bcc": {
        "name": "Basal cell carcinoma",
        "group": "Higher-risk lesion group",
        "note": "A common form of skin cancer. Medical review is recommended for suspicious lesions.",
    },
    "bkl": {
        "name": "Benign keratosis-like lesion",
        "group": "Lower-risk lesion group",
        "note": "Often benign, but visual similarity with other classes can confuse image models.",
    },
    "df": {
        "name": "Dermatofibroma",
        "group": "Lower-risk lesion group",
        "note": "Usually benign. This class has fewer samples in many public datasets.",
    },
    "mel": {
        "name": "Melanoma",
        "group": "Higher-risk lesion group",
        "note": "A serious cancer-risk class. Any possible melanoma signal needs professional review.",
    },
    "nv": {
        "name": "Melanocytic nevus",
        "group": "Lower-risk lesion group",
        "note": "Commonly a benign mole-like lesion in HAM10000, but not a medical clearance.",
    },
    "vasc": {
        "name": "Vascular lesion",
        "group": "Lower-risk lesion group",
        "note": "Often benign vascular lesion, but medical confirmation matters for real symptoms.",
    },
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
    brightness = float(gray.mean())
    contrast = float(gray.std())
    width, height = rgb.size

    notes = []
    if min(width, height) < 224:
        notes.append("Resolution is below the model input size; use a clearer lesion image if possible.")
    if brightness < 45:
        notes.append("Image looks dark; better lighting may improve reliability.")
    if brightness > 220:
        notes.append("Image looks overexposed; avoid flash glare.")
    if contrast < 25:
        notes.append("Image contrast is low; lesion borders may be difficult to analyze.")
    if not notes:
        notes.append("Basic image quality checks passed.")

    return {
        "width": width,
        "height": height,
        "brightness": brightness,
        "contrast": contrast,
        "notes": notes,
    }


def abcde_result(asymmetry, border, color, diameter, evolving):
    checks = {
        "Asymmetry": asymmetry,
        "Border irregularity": border,
        "Color variation": color,
        "Diameter above 6 mm": diameter,
        "Evolution or change": evolving,
    }
    score = sum(1 for value in checks.values() if value)
    if score >= 4:
        level = "High visual warning signs"
    elif score >= 2:
        level = "Moderate visual warning signs"
    elif score == 1:
        level = "One visual warning sign"
    else:
        level = "No selected ABCDE warning signs"
    return score, level, checks


def risk_band(probability, uncertain):
    if uncertain:
        return "Inconclusive - needs medical review", "warning"
    if probability >= 0.65:
        return "Higher-risk signal", "error"
    if probability >= 0.35:
        return "Moderate-risk signal", "warning"
    return "Lower-risk signal", "success"


def make_probability_frame(class_names, probabilities):
    rows = []
    for class_name, probability in zip(class_names, probabilities):
        info = CLASS_INFO.get(class_name, {})
        rows.append(
            {
                "Class": class_name,
                "Meaning": info.get("name", class_name),
                "Group": "Higher-risk lesion group" if class_name in CANCER_RISK_CLASSES else "Lower-risk lesion group",
                "Probability": float(probability),
            }
        )
    return pd.DataFrame(rows).sort_values("Probability", ascending=False)


def make_summary_text(
    label,
    confidence,
    cancer_probability,
    risk_label,
    source,
    top_three,
    quality,
    abcde_label,
    abcde_checks,
):
    info = CLASS_INFO.get(label, {"name": label, "group": "Unknown", "note": ""})
    selected_checks = [name for name, enabled in abcde_checks.items() if enabled]
    if not selected_checks:
        selected_checks = ["None selected"]

    lines = [
        "Skin Lesion Screening Report",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "Prediction Result",
        f"Predicted lesion type: {label}",
        f"Medical meaning: {info['name']}",
        f"Risk group: {info['group']}",
        f"Class confidence: {confidence:.2%}",
        f"Higher-risk estimate: {cancer_probability:.2%}",
        f"Decision-support output: {risk_label}",
        f"Risk source: {source}",
        "",
        "Top 3 Predictions",
    ]
    lines.extend(
        f"{index}. {row.Class} - {row.Meaning} - {row.Probability:.2%}"
        for index, row in enumerate(top_three.itertuples(index=False), start=1)
    )
    lines.extend(
        [
            "",
            "Image Quality",
            f"Resolution: {quality['width']} x {quality['height']}",
            f"Brightness: {quality['brightness']:.1f}",
            f"Contrast: {quality['contrast']:.1f}",
            "Quality notes: " + "; ".join(quality["notes"]),
            "",
            "ABCDE Awareness Checklist",
            f"Checklist result: {abcde_label}",
            "Selected signs: " + ", ".join(selected_checks),
            "",
            "Model Scope",
            "This model is trained for HAM10000-style dermoscopic lesion classification.",
            "It is educational screening support and not a replacement for dermatologist diagnosis.",
        ]
    )
    return "\n".join(lines)


st.set_page_config(page_title="Skin Lesion Screening System", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container {
        max-width: 1220px;
        padding-top: 1.5rem;
    }
    .page-title {
        font-size: 2rem;
        font-weight: 750;
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }
    .page-subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 1rem;
    }
    .status-box {
        border: 1px solid #d8dee9;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        background: #f8fafc;
    }
    .small-note {
        color: #64748b;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="page-title">Skin Lesion Screening</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="page-subtitle">Upload a lesion image to view classification, risk estimate, and basic image quality checks.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Dashboard")
    st.write("Lesion classes: 7")
    st.write("Risk groups: 2")
    st.divider()
    st.subheader("Model Status")
    st.write(f"7-class model: {'Available' if MODEL_PATH.exists() else 'Missing'}")
    st.write(f"Binary risk model: {'Available' if BINARY_MODEL_PATH.exists() else 'Not trained'}")
    st.divider()
    st.info("Best input: a clear dermoscopic lesion image.")
    st.warning("Screening support only. Not a medical diagnosis.")

mode_col, upload_col = st.columns([0.9, 1.4], gap="large")
with mode_col:
    image_type = st.radio(
        "Image type",
        ["Dermoscopic lesion image", "Normal phone/clinical photo"],
        horizontal=False,
    )
with upload_col:
    uploaded_file = st.file_uploader("Upload a skin lesion or mole image", type=["jpg", "jpeg", "png"])
    st.caption("For best results, upload a focused image where the lesion is clearly visible.")

if not MODEL_PATH.exists():
    st.error("The trained 7-class model is missing from models/skin_cancer_model.keras.")
elif uploaded_file:
    image = Image.open(uploaded_file)
    class_names = read_lines(CLASS_NAMES_PATH) or [f"class_{i}" for i in range(7)]
    multiclass_model = load_multiclass_model()
    probabilities = np.asarray(multiclass_model.predict(prepare_image(image), verbose=0)[0], dtype=float)
    probability_frame = make_probability_frame(class_names, probabilities)
    top_three = probability_frame.head(3)

    top_row = top_three.iloc[0]
    label = str(top_row["Class"])
    confidence = float(top_row["Probability"])
    second_confidence = float(top_three.iloc[1]["Probability"]) if len(top_three) > 1 else 0.0
    margin = confidence - second_confidence
    quality = image_quality(image)

    binary_probability = predict_binary_probability(image)
    if binary_probability is not None:
        cancer_probability = binary_probability
        source = "Binary risk model"
        threshold = load_threshold()
    else:
        cancer_probability = float(
            probability_frame.loc[probability_frame["Class"].isin(CANCER_RISK_CLASSES), "Probability"].sum()
        )
        source = "7-class model risk grouping"
        threshold = 0.5

    is_phone_photo = image_type.startswith("Normal")
    uncertain = confidence < 0.55 or margin < 0.15
    risk_label, risk_kind = risk_band(cancer_probability, uncertain)
    info = CLASS_INFO.get(label, {"name": label, "group": "Unknown", "note": ""})

    image_col, result_col = st.columns([0.85, 1.15], gap="large")
    with image_col:
        st.image(image, caption="Uploaded lesion image", width="stretch")
        st.subheader("Image Quality")
        q1, q2, q3 = st.columns(3)
        q1.metric("Resolution", f"{quality['width']} x {quality['height']}")
        q2.metric("Brightness", f"{quality['brightness']:.1f}")
        q3.metric("Contrast", f"{quality['contrast']:.1f}")
        for note in quality["notes"]:
            st.write(f"- {note}")

    with result_col:
        st.subheader("Screening Result")
        if risk_kind == "error":
            st.error(risk_label)
        elif risk_kind == "warning":
            st.warning(risk_label)
        else:
            st.success(risk_label)

        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("Higher-risk estimate", f"{cancer_probability:.2%}")
        metric_b.metric("Class confidence", f"{confidence:.2%}")
        metric_c.metric("Decision threshold", f"{threshold:.2f}")

        st.write(f"**Predicted lesion type:** `{label}` - {info['name']}")
        st.write(f"**Risk group:** {info['group']}")
        st.write(f"**Clinical note:** {info['note']}")
        st.caption(f"Risk source: {source}")

        if is_phone_photo:
            st.info("Phone photos may be less reliable because the model was trained mainly on dermoscopic images.")
        if uncertain:
            st.warning("The top prediction is not strongly separated from other classes, so the result is marked inconclusive.")

    overview_tab, top_tab, abcde_tab, report_tab = st.tabs(
        ["Summary", "Details", "ABCDE", "Report"]
    )

    with overview_tab:
        st.markdown(
            """
            <div class="status-box">
            <b>Input:</b> skin lesion image
            <br><b>Output:</b> lesion class, confidence, and risk estimate
            <br><b>Risk grouping:</b> mel, bcc, and akiec are grouped as higher-risk lesion classes.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_tab:
        st.subheader("Top 3 Predictions")
        top_display = top_three.copy()
        top_display["Probability"] = top_display["Probability"].map(lambda value: f"{value:.2%}")
        st.dataframe(top_display, width="stretch", hide_index=True)

        st.subheader("All Class Probabilities")
        chart_frame = probability_frame.copy()
        chart_frame["Probability"] = chart_frame["Probability"].astype(float)
        st.bar_chart(chart_frame, x="Class", y="Probability", color="Group")
        full_display = probability_frame.copy()
        full_display["Probability"] = full_display["Probability"].map(lambda value: f"{value:.2%}")
        st.dataframe(full_display, width="stretch", hide_index=True)

    with abcde_tab:
        st.write("Select any visible warning signs.")
        c1, c2 = st.columns(2)
        with c1:
            asymmetry = st.checkbox("A - Asymmetry", key="abcde_asymmetry")
            border = st.checkbox("B - Irregular border", key="abcde_border")
            color = st.checkbox("C - Multiple colors", key="abcde_color")
        with c2:
            diameter = st.checkbox("D - Diameter above 6 mm", key="abcde_diameter")
            evolving = st.checkbox("E - Evolving or changing", key="abcde_evolving")
        abcde_score, abcde_label, abcde_checks = abcde_result(asymmetry, border, color, diameter, evolving)
        st.metric("ABCDE score", f"{abcde_score}/5")
        if abcde_score >= 4:
            st.error(abcde_label)
        elif abcde_score >= 2:
            st.warning(abcde_label)
        else:
            st.success(abcde_label)
        st.caption("Awareness checklist only. Not a diagnosis.")

    with report_tab:
        asymmetry = st.session_state.get("abcde_asymmetry", False)
        border = st.session_state.get("abcde_border", False)
        color = st.session_state.get("abcde_color", False)
        diameter = st.session_state.get("abcde_diameter", False)
        evolving = st.session_state.get("abcde_evolving", False)
        abcde_score, abcde_label, abcde_checks = abcde_result(asymmetry, border, color, diameter, evolving)
        report = make_summary_text(
            label,
            confidence,
            cancer_probability,
            risk_label,
            source,
            top_three,
            quality,
            abcde_label,
            abcde_checks,
        )
        st.download_button(
            "Download prediction report",
            data=report,
            file_name="skin_lesion_screening_report.txt",
            mime="text/plain",
        )
else:
    st.info("Upload a skin lesion image to begin.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Upload**\n\nChoose a clear lesion image.")
    c2.markdown("**Review**\n\nCheck class and risk estimate.")
    c3.markdown("**Report**\n\nDownload the result summary.")
