from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(r"C:\Users\mohdh\.vscode\SkinCancerDetection")
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
OUT = REPORTS / "Advanced_Skin_Cancer_Colab_Training_Guide.docx"

BLUE = RGBColor(31, 78, 121)
DARK = RGBColor(20, 45, 70)
GRAY = RGBColor(90, 98, 108)
RED = RGBColor(160, 35, 35)
GREEN = RGBColor(25, 110, 70)


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text, bold=False, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    r.bold = bold
    r.font.name = "Calibri"
    r.font.size = Pt(9.5)
    if color:
        r.font.color.rgb = color
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        set_cell(t.rows[0].cells[i], h, True, DARK)
        shade(t.rows[0].cells[i], "DDEBF7")
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return t


def heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for r in p.runs:
        r.font.name = "Calibri"
        r.font.color.rgb = BLUE if level <= 2 else DARK
    return p


def body(doc, text, bold_start=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.12
    if bold_start and text.startswith(bold_start):
        r1 = p.add_run(bold_start)
        r1.bold = True
        r2 = p.add_run(text[len(bold_start):])
        runs = [r1, r2]
    else:
        runs = [p.add_run(text)]
    for r in runs:
        r.font.name = "Calibri"
        r.font.size = Pt(10.5)
    return p


def bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        r.font.name = "Calibri"
        r.font.size = Pt(10.5)


def numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(item)
        r.font.name = "Calibri"
        r.font.size = Pt(10.5)


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.right_indent = Inches(0.12)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.0
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F2F4F7")
    p_pr.append(shd)
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    return p


def callout(doc, title, text, kind="info"):
    colors = {"info": "EAF2F8", "warning": "FFF2CC", "danger": "FCE4D6", "success": "E2F0D9"}
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    shade(t.cell(0, 0), colors[kind])
    p = t.cell(0, 0).paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(title + "\n")
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r2 = p.add_run(text)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10)
    doc.add_paragraph()


def page_break(doc):
    doc.add_page_break()


doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.7)
sec.bottom_margin = Inches(0.7)
sec.left_margin = Inches(0.8)
sec.right_margin = Inches(0.8)
sec.header_distance = Inches(0.35)
sec.footer_distance = Inches(0.35)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10.5)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.12

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = footer.add_run("Advanced Skin Cancer Model - Google Colab Training Guide")
fr.font.name = "Calibri"
fr.font.size = Pt(8.5)
fr.font.color.rgb = GRAY

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(20)
p.paragraph_format.space_after = Pt(8)
r = p.add_run("Advanced Skin Cancer Detection Model")
r.bold = True
r.font.name = "Calibri"
r.font.size = Pt(23)
r.font.color.rgb = DARK

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(18)
r = p.add_run("Complete Google Colab GPU Training Guide")
r.font.name = "Calibri"
r.font.size = Pt(15)
r.font.color.rgb = BLUE

callout(doc, "Purpose", "Train a stronger cancer-risk vs non-cancer model using clinical skin photographs in Google Colab, without heating or heavily using your local CPU.", "success")

table(doc, ["Item", "Recommended Choice"], [
    ("Main task", "Binary classification: cancer-risk vs non-cancer"),
    ("Primary dataset", "PAD-UFES-20 clinical/smartphone photographs"),
    ("Independent test dataset", "DDI diverse clinical images"),
    ("Model", "EfficientNetV2B0 or EfficientNetV2B2"),
    ("Hardware", "Google Colab T4 GPU or better"),
    ("Main safety metric", "Cancer sensitivity/recall, not accuracy alone"),
    ("Output", "cancer_binary_model.keras and binary_threshold.txt"),
], [2.0, 4.7])

heading(doc, "Important Medical and Technical Warning")
body(doc, "This project is an educational screening-support system, not a medical diagnosis tool. A model cannot reliably identify cancer from every possible internet or phone image. Clinical deployment requires dermatologist supervision, representative data, external validation, and regulatory review.")

page_break(doc)
heading(doc, "1. Why Your Current Model Failed")
body(doc, "Your report predicted nv with only 34.31% class confidence and estimated 22.37% cancer risk. That is a weak, uncertain result. The uploaded image is a normal clinical photograph showing surrounding face and skin. HAM10000 mainly contains tightly framed dermoscopic lesion images captured with specialized equipment.")

table(doc, ["Current Training Data", "Uploaded Image"], [
    ("Dermoscopic close-up", "Clinical photograph"),
    ("Lesion fills most of image", "Large amount of surrounding skin"),
    ("Controlled imaging style", "Different camera, distance, lighting and compression"),
    ("Seven-class imbalance dominated by nv", "Cancer appearance may not resemble HAM10000 examples"),
], [3.3, 3.3])

callout(doc, "Core lesson", "The training images must look like the images users will upload. A dermoscopy-only model should not be expected to classify ordinary clinical photographs correctly.", "warning")

heading(doc, "2. The Correct Project Architecture")
body(doc, "Use two separate models instead of forcing one model to answer every question:")
table(doc, ["Model", "Purpose", "Priority"], [
    ("Binary clinical-image model", "Cancer-risk vs non-cancer", "Primary decision model"),
    ("Seven-class dermoscopy model", "Possible lesion type such as nv, mel or bcc", "Secondary explanation only"),
], [2.0, 3.4, 1.3])

body(doc, "The Streamlit application should display the binary model's cancer-risk probability as the main result. The seven-class result should be shown separately and clearly labelled as lesion-type support.")

heading(doc, "3. Dataset Selection")
table(doc, ["Dataset", "Image Type", "Recommended Use"], [
    ("PAD-UFES-20", "Clinical smartphone photographs", "Primary training and validation"),
    ("DDI", "Diverse clinical photographs", "Independent external testing"),
    ("HAM10000 / ISIC", "Mostly dermoscopic images", "Separate dermoscopy model or optional additional domain"),
], [1.7, 2.2, 2.8])

body(doc, "PAD-UFES-20 contains 2,298 clinical images from 1,373 patients and 1,641 lesions. It includes three skin cancers and three other lesion diagnoses; the reported cancer cases are biopsy-confirmed. DDI contains 656 curated, pathologically confirmed clinical images with diverse skin tones and is valuable for external testing.")

page_break(doc)
heading(doc, "4. Prepare Google Colab")
numbered(doc, [
    "Open https://colab.research.google.com/ and sign in with your Google account.",
    "Create a new notebook.",
    "Select Runtime > Change runtime type.",
    "Choose T4 GPU under Hardware accelerator and save.",
    "Run the GPU check below.",
])
code(doc, "import tensorflow as tf\nprint(tf.__version__)\nprint(tf.config.list_physical_devices('GPU'))")
body(doc, "Expected result: the GPU list should contain a device. If it is empty, reconnect the runtime and confirm that T4 GPU is selected.")

heading(doc, "5. Store the Dataset in Google Drive")
numbered(doc, [
    "Download PAD-UFES-20 from its official repository or an authorized dataset mirror.",
    "Keep the metadata CSV and image folder together.",
    "Upload the dataset ZIP to Google Drive, for example under MyDrive/skin_project/.",
    "Do not manually relabel images from their appearance. Use only the verified metadata diagnosis.",
])
code(doc, "from google.colab import drive\ndrive.mount('/content/drive')\n\n!mkdir -p /content/skin_data\n!unzip -q '/content/drive/MyDrive/skin_project/PAD-UFES-20.zip' -d /content/skin_data")

callout(doc, "Data licensing", "Before downloading or redistributing a dataset, read its license and usage conditions. Keep patient data private and use only de-identified public research data.", "warning")

heading(doc, "6. Inspect Files and Metadata")
code(doc, "from pathlib import Path\nimport pandas as pd\n\nDATA_ROOT = Path('/content/skin_data')\nprint(list(DATA_ROOT.rglob('*.csv'))[:10])\nprint('Images:', len(list(DATA_ROOT.rglob('*.png'))) + len(list(DATA_ROOT.rglob('*.jpg'))))")
body(doc, "Open the metadata CSV and inspect the actual column names. PAD-UFES-20 versions may use names such as img_id, diagnostic, patient_id, lesion_id or similar. Adjust the code to the exact names in your file.")
code(doc, "csv_path = list(DATA_ROOT.rglob('*.csv'))[0]\ndf = pd.read_csv(csv_path)\nprint(df.columns.tolist())\nprint(df.head())\nprint(df['diagnostic'].value_counts())")

page_break(doc)
heading(doc, "7. Create Safe Labels")
body(doc, "Create labels from the verified diagnosis column. A reasonable project mapping is shown below; confirm the exact diagnostic codes in your metadata before running it.")
table(doc, ["Diagnosis", "Project Label"], [
    ("BCC - basal cell carcinoma", "cancer_risk"),
    ("MEL - melanoma", "cancer_risk"),
    ("SCC - squamous cell carcinoma", "cancer_risk"),
    ("ACK - actinic keratosis", "pre_cancer or cancer_risk for conservative triage"),
    ("NEV - nevus", "non_cancer"),
    ("SEK - seborrheic keratosis", "non_cancer"),
], [3.5, 3.1])

code(doc, "CANCER = {'BCC', 'MEL', 'SCC'}\nPRE_CANCER = {'ACK'}\nNON_CANCER = {'NEV', 'SEK'}\n\ndef map_label(value):\n    value = str(value).upper().strip()\n    if value in CANCER or value in PRE_CANCER:\n        return 1  # cancer-risk / needs medical review\n    if value in NON_CANCER:\n        return 0  # non-cancer class in this dataset\n    return None\n\ndf['target'] = df['diagnostic'].map(map_label)\ndf = df.dropna(subset=['target']).copy()\ndf['target'] = df['target'].astype(int)\nprint(df['target'].value_counts())")

callout(doc, "Do not invent labels", "If a diagnosis is unknown or not represented in your mapping, remove it from this binary experiment. Never label an uncertain condition as benign just to make the code run.", "danger")

heading(doc, "8. Match Metadata to Image Paths")
code(doc, "IMAGE_ROOT = DATA_ROOT / 'images'  # change if necessary\n\ndef find_image(image_id):\n    for ext in ('.png', '.jpg', '.jpeg'):\n        path = IMAGE_ROOT / f'{image_id}{ext}'\n        if path.exists():\n            return str(path)\n    return None\n\ndf['image_path'] = df['img_id'].apply(find_image)\ndf = df.dropna(subset=['image_path']).reset_index(drop=True)\nprint('Usable images:', len(df))")

heading(doc, "9. Patient-level Data Split")
body(doc, "Never split only by image when one patient can have multiple images. Otherwise the model may see the same patient's lesion in training and validation, producing misleadingly high results.")
code(doc, "from sklearn.model_selection import GroupShuffleSplit\n\ngroup_col = 'patient_id'  # use lesion_id if patient_id is unavailable\nfirst = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)\ntrain_idx, temp_idx = next(first.split(df, groups=df[group_col]))\ntrain_df = df.iloc[train_idx].reset_index(drop=True)\ntemp_df = df.iloc[temp_idx].reset_index(drop=True)\n\nsecond = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)\nval_idx, test_idx = next(second.split(temp_df, groups=temp_df[group_col]))\nval_df = temp_df.iloc[val_idx].reset_index(drop=True)\ntest_df = temp_df.iloc[test_idx].reset_index(drop=True)\n\nprint(len(train_df), len(val_df), len(test_df))\nprint(train_df.target.value_counts(normalize=True))")

page_break(doc)
heading(doc, "10. Build the TensorFlow Input Pipeline")
code(doc, "import numpy as np\nimport tensorflow as tf\n\nIMG_SIZE = 300\nBATCH_SIZE = 16\nAUTOTUNE = tf.data.AUTOTUNE\n\ndef load_image(path, label):\n    image = tf.io.read_file(path)\n    image = tf.image.decode_image(image, channels=3, expand_animations=False)\n    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))\n    image.set_shape((IMG_SIZE, IMG_SIZE, 3))\n    return tf.cast(image, tf.float32), tf.cast(label, tf.float32)\n\ndef make_dataset(frame, training=False):\n    ds = tf.data.Dataset.from_tensor_slices((frame.image_path.values, frame.target.values))\n    if training:\n        ds = ds.shuffle(len(frame), seed=42)\n    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)\n    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)\n\ntrain_ds = make_dataset(train_df, True)\nval_ds = make_dataset(val_df)\ntest_ds = make_dataset(test_df)")

heading(doc, "11. Correct Class Imbalance")
body(doc, "Cancer images are often much fewer than non-cancer images. Class weighting makes mistakes on the cancer class more costly during training.")
code(doc, "from sklearn.utils.class_weight import compute_class_weight\n\nweights = compute_class_weight(\n    class_weight='balanced',\n    classes=np.array([0, 1]),\n    y=train_df.target.values,\n)\nclass_weight = {0: float(weights[0]), 1: float(weights[1])}\nprint(class_weight)")

heading(doc, "12. Build EfficientNetV2")
code(doc, "augmentation = tf.keras.Sequential([\n    tf.keras.layers.RandomFlip('horizontal'),\n    tf.keras.layers.RandomRotation(0.10),\n    tf.keras.layers.RandomZoom(0.12),\n    tf.keras.layers.RandomContrast(0.12),\n])\n\nbase = tf.keras.applications.EfficientNetV2B0(\n    include_top=False,\n    weights='imagenet',\n    input_shape=(IMG_SIZE, IMG_SIZE, 3),\n)\nbase.trainable = False\n\ninputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))\nx = augmentation(inputs)\nx = tf.keras.applications.efficientnet_v2.preprocess_input(x)\nx = base(x, training=False)\nx = tf.keras.layers.GlobalAveragePooling2D()(x)\nx = tf.keras.layers.Dropout(0.40)(x)\noutputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)\nmodel = tf.keras.Model(inputs, outputs)\n\nmodel.compile(\n    optimizer=tf.keras.optimizers.Adam(1e-4),\n    loss='binary_crossentropy',\n    metrics=[\n        tf.keras.metrics.AUC(name='roc_auc'),\n        tf.keras.metrics.AUC(name='pr_auc', curve='PR'),\n        tf.keras.metrics.Recall(name='sensitivity'),\n        tf.keras.metrics.Precision(name='precision'),\n    ],\n)")

page_break(doc)
heading(doc, "13. Stage 1 Training")
code(doc, "callbacks = [\n    tf.keras.callbacks.ModelCheckpoint(\n        '/content/cancer_binary_stage1.keras',\n        monitor='val_pr_auc', mode='max', save_best_only=True),\n    tf.keras.callbacks.EarlyStopping(\n        monitor='val_pr_auc', mode='max', patience=5, restore_best_weights=True),\n    tf.keras.callbacks.ReduceLROnPlateau(\n        monitor='val_pr_auc', mode='max', factor=0.5, patience=2),\n]\n\nhistory1 = model.fit(\n    train_ds, validation_data=val_ds, epochs=15,\n    class_weight=class_weight, callbacks=callbacks)")

heading(doc, "14. Stage 2 Fine-tuning")
code(doc, "base.trainable = True\nfor layer in base.layers[:-40]:\n    layer.trainable = False\n\nmodel.compile(\n    optimizer=tf.keras.optimizers.Adam(1e-5),\n    loss='binary_crossentropy',\n    metrics=[\n        tf.keras.metrics.AUC(name='roc_auc'),\n        tf.keras.metrics.AUC(name='pr_auc', curve='PR'),\n        tf.keras.metrics.Recall(name='sensitivity'),\n        tf.keras.metrics.Precision(name='precision'),\n    ],\n)\n\nhistory2 = model.fit(\n    train_ds, validation_data=val_ds, epochs=15,\n    class_weight=class_weight, callbacks=callbacks)")

callout(doc, "GPU memory error", "If Colab reports out-of-memory, reduce BATCH_SIZE from 16 to 8. Do not reduce image quality first unless necessary.", "warning")

heading(doc, "15. Choose a Cancer-sensitive Threshold")
body(doc, "The default threshold of 0.50 is not automatically the safest. Select a threshold on the validation set that reaches a target cancer sensitivity, such as 90%, while keeping the best possible specificity.")
code(doc, "from sklearn.metrics import roc_curve, classification_report, confusion_matrix\n\ny_val = val_df.target.values.astype(int)\np_val = model.predict(val_ds).reshape(-1)\nfpr, tpr, thresholds = roc_curve(y_val, p_val)\n\nvalid = np.where(tpr >= 0.90)[0]\nidx = valid[np.argmin(fpr[valid])] if len(valid) else np.argmax(tpr - fpr)\nthreshold = float(thresholds[idx])\nprint('Selected threshold:', threshold)\n\ny_pred = (p_val >= threshold).astype(int)\nprint(classification_report(y_val, y_pred, target_names=['non-cancer', 'cancer-risk']))\nprint(confusion_matrix(y_val, y_pred))")

page_break(doc)
heading(doc, "16. Final Test Evaluation")
body(doc, "Use the test set only after model and threshold decisions are complete. Report all metrics honestly.")
code(doc, "from sklearn.metrics import roc_auc_score, average_precision_score\n\ny_test = test_df.target.values.astype(int)\np_test = model.predict(test_ds).reshape(-1)\ny_test_pred = (p_test >= threshold).astype(int)\n\nprint('ROC-AUC:', roc_auc_score(y_test, p_test))\nprint('PR-AUC:', average_precision_score(y_test, p_test))\nprint(classification_report(y_test, y_test_pred, target_names=['non-cancer', 'cancer-risk']))\nprint(confusion_matrix(y_test, y_test_pred))")

table(doc, ["Metric", "Meaning", "Priority"], [
    ("Sensitivity / Recall", "Percentage of actual cancer-risk cases detected", "Highest priority"),
    ("Specificity", "Percentage of non-cancer cases correctly rejected", "Important"),
    ("PR-AUC", "Performance when the positive class is rare", "Very important"),
    ("ROC-AUC", "Overall ranking ability", "Important"),
    ("Accuracy", "Overall percentage correct", "Can be misleading"),
    ("False negatives", "Cancer-risk images predicted as non-cancer", "Must be reported"),
], [1.5, 3.4, 1.7])

heading(doc, "17. External Testing on DDI")
body(doc, "Do not train on DDI if you want to use it as an external test set. Convert its verified malignant/benign labels to the same binary definition, run predictions, and report results separately. External performance is usually lower than internal validation performance; that is normal and more honest.")

heading(doc, "18. Save and Download the Model")
code(doc, "from pathlib import Path\n\nmodel.save('/content/cancer_binary_model.keras')\nPath('/content/binary_threshold.txt').write_text(str(threshold))\n\nfrom google.colab import files\nfiles.download('/content/cancer_binary_model.keras')\nfiles.download('/content/binary_threshold.txt')")

heading(doc, "19. Add the Model to Your Project")
numbered(doc, [
    "Download cancer_binary_model.keras and binary_threshold.txt from Colab.",
    "Copy cancer_binary_model.keras into C:\\Users\\mohdh\\.vscode\\SkinCancerDetection\\models.",
    "Copy binary_threshold.txt into C:\\Users\\mohdh\\.vscode\\SkinCancerDetection\\reports.",
    "Restart the Streamlit application.",
    "Confirm that the app displays Risk source: Binary cancer-risk model.",
])
code(doc, "cd \"C:\\Users\\mohdh\\.vscode\\SkinCancerDetection\"\n.\\.venv\\Scripts\\python.exe -m streamlit run app.py")

page_break(doc)
heading(doc, "20. Test the Complete System")
numbered(doc, [
    "Test clinical photographs similar to PAD-UFES-20, not only dermoscopic images.",
    "Use known labelled test images that were never used for training.",
    "Test both cancer-risk and non-cancer cases.",
    "Record the predicted probability, threshold, true label and result.",
    "Inspect false negatives first because they are the most concerning errors.",
    "Do not evaluate performance using random internet images with uncertain diagnoses.",
])

table(doc, ["Check", "Pass Condition"], [
    ("Model source", "App says Binary cancer-risk model"),
    ("Image domain", "Clinical photo resembles training data"),
    ("Cancer sensitivity", "Target reached on held-out test data"),
    ("Patient leakage", "No patient appears in multiple splits"),
    ("External validation", "DDI or another independent clinical dataset tested"),
    ("Uncertainty", "Low-confidence results are labelled inconclusive"),
], [2.1, 4.5])

heading(doc, "21. Recommended App Safety Rules")
bullets(doc, [
    "If image quality is poor, refuse prediction and request a clearer image.",
    "If probability is close to the threshold, display Inconclusive instead of benign.",
    "Never display Medically safe or No cancer. Use lower-risk signal with a disclaimer.",
    "Show that any changing, bleeding, painful or persistent lesion needs medical review.",
    "Keep clinical-photo and dermoscopy models separate unless trained with explicit domain handling.",
])

heading(doc, "22. Common Errors")
table(doc, ["Problem", "Solution"], [
    ("No GPU shown", "Runtime > Change runtime type > T4 GPU, then reconnect"),
    ("Dataset path not found", "Inspect Drive paths with !find or Path.rglob"),
    ("Out of memory", "Reduce batch size to 8"),
    ("Model predicts non-cancer always", "Check labels, class weights and cancer sample count"),
    ("Very high validation score", "Check patient leakage and duplicate images"),
    ("Good validation, poor internet images", "Domain mismatch; train on matching clinical images"),
    ("Model download fails", "Use the Colab Files panel and download manually"),
], [2.4, 4.2])

heading(doc, "23. Final Project Checklist")
bullets(doc, [
    "Dataset license reviewed.",
    "Verified clinical labels used.",
    "Cancer-risk mapping documented.",
    "Patient-level train/validation/test split used.",
    "Class imbalance handled.",
    "EfficientNet trained in two stages on Colab GPU.",
    "Threshold selected using validation sensitivity.",
    "Test set evaluated only once decisions were complete.",
    "External clinical-image dataset evaluated.",
    "False negatives reported.",
    "Model and threshold copied into the Streamlit project.",
    "Educational-use disclaimer visible.",
])

heading(doc, "24. Viva Answer")
callout(doc, "Suggested answer", "My original HAM10000 model was trained mainly on dermoscopic images and was biased toward the common nv class. It failed on ordinary clinical photographs because of domain mismatch and class imbalance. I improved the project by training a separate binary cancer-risk model on clinical smartphone images using EfficientNetV2 in Google Colab. I used patient-level splitting, class weights, two-stage fine-tuning, cancer sensitivity, PR-AUC, threshold optimization, and external testing. The model remains an educational screening-support tool rather than a medical diagnosis system.", "info")

heading(doc, "25. References")
bullets(doc, [
    "PAD-UFES-20 paper: https://arxiv.org/abs/2007.00478",
    "DDI performance and diversity paper: https://arxiv.org/abs/2203.08807",
    "Fitzpatrick17k clinical-image evaluation paper: https://arxiv.org/abs/2104.09957",
    "ISIC Archive: https://www.isic-archive.com/",
    "Google Colab: https://colab.research.google.com/",
])

body(doc, "Prepared for the SkinCancerDetection major project. Always consult a qualified dermatologist for real medical concerns.")

doc.save(OUT)
print(OUT)
