from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).parent
OUT_DOCX = ROOT / "reports" / "Skin_Cancer_Detection_Project_Report.docx"
TRAINING_CURVE = ROOT / "reports" / "figures" / "training_curves.png"


BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
LIGHT_GRAY = "F2F4F7"
LIGHT_BLUE = "E8EEF5"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(str(text))
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(10)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_widths(table, widths):
    for row in table.rows:
        for idx, width in enumerate(widths):
            row.cells[idx].width = Inches(width)


def add_heading(doc, text, level=1):
    paragraph = doc.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.name = "Calibri"
        if level == 1:
            run.font.color.rgb = BLUE
            run.font.size = Pt(16)
        elif level == 2:
            run.font.color.rgb = BLUE
            run.font.size = Pt(13)
        else:
            run.font.color.rgb = DARK_BLUE
            run.font.size = Pt(12)
    return paragraph


def add_body(doc, text):
    paragraph = doc.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.10
    for run in paragraph.runs:
        run.font.name = "Calibri"
        run.font.size = Pt(11)
    return paragraph


def add_bullets(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run(item)
        run.font.name = "Calibri"
        run.font.size = Pt(11)


def add_numbered(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run(item)
        run.font.name = "Calibri"
        run.font.size = Pt(11)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        set_cell_text(header_cells[idx], header, bold=True)
        set_cell_shading(header_cells[idx], LIGHT_GRAY)

    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)

    if widths:
        set_table_widths(table, widths)
    doc.add_paragraph()
    return table


def add_footer(section):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Skin Cancer Detection Using Machine Learning")
    run.font.name = "Calibri"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(89, 89, 89)


def build_document():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    add_footer(section)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    run = title.add_run("Skin Cancer Detection Using Machine Learning")
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(22)
    run.font.color.rgb = DARK_BLUE

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(18)
    run = subtitle.add_run("Major Project Report and Viva Preparation Guide")
    run.font.name = "Calibri"
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(89, 89, 89)

    meta_rows = [
        ("Project Type", "Machine Learning / Deep Learning Image Classification"),
        ("Dataset", "HAM10000 Kaggle dataset"),
        ("Model", "MobileNetV2 transfer learning with TensorFlow/Keras"),
        ("Application", "Streamlit web application for image upload and prediction"),
        ("Important Note", "Educational screening support only, not a medical diagnosis system"),
    ]
    add_table(doc, ["Item", "Details"], meta_rows, [1.8, 4.5])

    add_heading(doc, "1. Abstract")
    add_body(
        doc,
        "This project builds a machine learning system for classifying skin lesion images. "
        "The system uses the HAM10000 dataset and transfer learning with MobileNetV2. "
        "Images are organized into seven diagnosis classes, trained using TensorFlow/Keras, "
        "and deployed through a Streamlit web app. The model predicts the most likely lesion "
        "class and displays confidence scores for all classes.",
    )

    add_heading(doc, "2. Problem Statement")
    add_body(
        doc,
        "Skin cancer can be difficult to identify visually without expert medical knowledge. "
        "The goal of this academic project is to create a computer-assisted image classification "
        "system that can analyze a lesion image and predict its likely class. The system is not "
        "intended to replace doctors, but it demonstrates how deep learning can support early "
        "screening and awareness.",
    )

    add_heading(doc, "3. Objectives")
    add_bullets(
        doc,
        [
            "Prepare the HAM10000 Kaggle dataset into train, validation, and test folders.",
            "Train a convolutional neural network using transfer learning.",
            "Classify skin lesion images into seven HAM10000 diagnosis classes.",
            "Display prediction confidence and class probabilities in a web interface.",
            "Evaluate model performance using accuracy, AUC, precision, recall, F1-score, and confusion matrix.",
            "Explain cancer-risk classes and benign classes for project demonstration.",
        ],
    )

    add_heading(doc, "4. Dataset Details")
    add_body(
        doc,
        "The model was trained using the HAM10000 dataset downloaded from Kaggle. "
        "The original dataset contains lesion images and a metadata CSV file. A preparation "
        "script reads the metadata file, finds the correct image for each image_id, and splits "
        "the images into class-wise folders.",
    )
    add_table(
        doc,
        ["Split", "Number of Images", "Purpose"],
        [
            ("Training", "7,009", "Used by the model to learn image patterns"),
            ("Validation", "1,503", "Used during training to monitor generalization"),
            ("Test", "1,503", "Reserved dataset split for final testing/reference"),
            ("Total", "10,015", "Complete prepared HAM10000 image set"),
        ],
        [1.4, 1.5, 3.4],
    )

    add_heading(doc, "5. Diagnosis Classes and Cancer Meaning")
    add_body(
        doc,
        "HAM10000 is a seven-class dataset. The model predicts one of these seven labels. "
        "For project explanation, these labels can be mapped into cancer-risk and usually "
        "benign categories. This mapping is for educational interpretation only.",
    )
    add_table(
        doc,
        ["Code", "Full Meaning", "Project Interpretation"],
        [
            ("akiec", "Actinic keratoses and intraepithelial carcinoma", "Cancer-risk / pre-cancer or early cancer-related"),
            ("bcc", "Basal cell carcinoma", "Cancer-risk"),
            ("bkl", "Benign keratosis-like lesions", "Usually non-cancer"),
            ("df", "Dermatofibroma", "Usually non-cancer"),
            ("mel", "Melanoma", "Cancer-risk"),
            ("nv", "Melanocytic nevi", "Usually non-cancer / common mole"),
            ("vasc", "Vascular lesions", "Usually non-cancer"),
        ],
        [0.8, 3.2, 2.3],
    )
    add_body(
        doc,
        "Important viva point: nv does not mean skin cancer. nv means melanocytic nevus, "
        "which is usually a benign mole. In this project, mel, bcc, and akiec are treated "
        "as higher-risk classes, while nv, bkl, df, and vasc are treated as usually non-cancer classes.",
    )

    add_heading(doc, "6. System Architecture")
    add_numbered(
        doc,
        [
            "User uploads or selects a skin lesion image.",
            "The image is resized to 224 x 224 pixels.",
            "The trained MobileNetV2-based model processes the image.",
            "The model outputs probabilities for seven classes.",
            "The class with the highest probability is shown as the prediction.",
            "The Streamlit app displays the prediction, confidence, and probability chart.",
        ],
    )

    add_heading(doc, "7. Tools and Technologies")
    add_table(
        doc,
        ["Technology", "Use in Project"],
        [
            ("Python", "Main programming language"),
            ("TensorFlow / Keras", "Model building, training, saving, and prediction"),
            ("MobileNetV2", "Pre-trained convolutional neural network for transfer learning"),
            ("Streamlit", "Web interface for uploading images and showing predictions"),
            ("Pandas", "Reading and processing metadata"),
            ("scikit-learn", "Train/validation/test splitting and evaluation reports"),
            ("Matplotlib", "Training accuracy/loss visualization"),
            ("Pillow", "Image reading and preprocessing"),
        ],
        [1.8, 4.5],
    )

    add_heading(doc, "8. Data Preparation")
    add_body(
        doc,
        "The Kaggle ZIP contains image folders and HAM10000_metadata.csv. The custom "
        "prepare_ham10000.py script uses the CSV dx column as the class label, then copies "
        "each image into dataset/train, dataset/val, or dataset/test. Stratified splitting is "
        "used so each class is represented in all three splits.",
    )
    add_table(
        doc,
        ["Step", "Description"],
        [
            ("1", "Read HAM10000_metadata.csv from the Kaggle archive."),
            ("2", "Find each image by its image_id."),
            ("3", "Use the dx column as the diagnosis label."),
            ("4", "Split images into train, validation, and test sets."),
            ("5", "Copy images into folder names matching their class labels."),
        ],
        [0.7, 5.6],
    )

    add_heading(doc, "9. Model Architecture")
    add_body(
        doc,
        "The project uses transfer learning. Instead of training a CNN from scratch, it uses "
        "MobileNetV2 pre-trained on ImageNet as a feature extractor. The top classification "
        "layer is removed, and a new classification head is added for the seven HAM10000 classes.",
    )
    add_bullets(
        doc,
        [
            "Input image size: 224 x 224 x 3.",
            "Base model: MobileNetV2 without the original top layer.",
            "Base model weights: ImageNet pre-trained weights.",
            "Data augmentation: random flip, rotation, zoom, and contrast.",
            "Pooling layer: GlobalAveragePooling2D.",
            "Regularization: Dropout with 0.35 rate.",
            "Output layer: Dense layer with seven neurons and softmax activation.",
        ],
    )

    add_heading(doc, "10. Training Configuration")
    add_table(
        doc,
        ["Parameter", "Value"],
        [
            ("Epochs", "10"),
            ("Batch size", "32"),
            ("Optimizer", "Adam"),
            ("Learning rate", "0.0001"),
            ("Loss function", "Categorical crossentropy"),
            ("Metrics", "Accuracy and AUC"),
            ("Callbacks", "ModelCheckpoint and EarlyStopping"),
            ("Saved model", "models/skin_cancer_model.keras"),
        ],
        [2.0, 4.3],
    )

    add_heading(doc, "11. Training Results")
    add_body(
        doc,
        "The trained model reached approximately 74.32% validation accuracy and 95.36% "
        "validation AUC after training. AUC is high because the model is fairly good at "
        "ranking class probabilities, but class-level performance is uneven due to dataset imbalance.",
    )
    add_table(
        doc,
        ["Metric", "Value"],
        [
            ("Validation Accuracy", "74.32%"),
            ("Validation AUC", "95.36%"),
            ("Weighted F1-score", "0.71"),
            ("Macro F1-score", "0.39"),
        ],
        [2.2, 4.1],
    )

    if TRAINING_CURVE.exists():
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run()
        run.add_picture(str(TRAINING_CURVE), width=Inches(5.8))
        caption = doc.add_paragraph("Figure 1: Training and validation accuracy/loss curves.")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.space_after = Pt(8)
        for run in caption.runs:
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(89, 89, 89)

    add_heading(doc, "12. Class-wise Performance")
    add_table(
        doc,
        ["Class", "Precision", "Recall", "F1-score", "Support"],
        [
            ("akiec", "0.43", "0.06", "0.11", "49"),
            ("bcc", "0.58", "0.34", "0.43", "77"),
            ("bkl", "0.41", "0.51", "0.46", "165"),
            ("df", "0.00", "0.00", "0.00", "18"),
            ("mel", "0.51", "0.21", "0.30", "167"),
            ("nv", "0.82", "0.95", "0.88", "1006"),
            ("vasc", "0.69", "0.43", "0.53", "21"),
        ],
        [1.2, 1.2, 1.2, 1.2, 1.1],
    )
    add_body(
        doc,
        "The class nv performs best because the dataset has many nv images. Smaller classes "
        "such as df are harder for the model because they have fewer examples. This is an "
        "important limitation and should be discussed honestly in viva.",
    )

    add_heading(doc, "13. How the Web Application Works")
    add_body(
        doc,
        "The Streamlit app loads the saved Keras model from the models folder. When a user "
        "uploads an image, the app converts it to RGB, resizes it to 224 x 224 pixels, and "
        "passes it to the model. The app then displays the highest-probability class, its "
        "confidence percentage, and a bar chart of all class probabilities.",
    )
    add_table(
        doc,
        ["File", "Purpose"],
        [
            ("prepare_ham10000.py", "Prepares the Kaggle dataset into class folders"),
            ("train.py", "Trains the MobileNetV2 transfer-learning model"),
            ("predict.py", "Runs prediction from the command line"),
            ("app.py", "Runs the Streamlit web interface"),
            ("requirements.txt", "Lists required Python packages"),
        ],
        [2.0, 4.3],
    )

    add_heading(doc, "14. How to Run the Project")
    add_body(doc, "Open PowerShell inside the project folder and run these commands:")
    add_table(
        doc,
        ["Task", "Command"],
        [
            ("Prepare dataset", 'python prepare_ham10000.py "C:\\Users\\mohdh\\Downloads\\archive (1).zip"'),
            ("Train model", "python train.py --epochs 10 --batch-size 32"),
            ("Test one image", 'python predict.py "dataset\\test\\mel\\image_name.jpg"'),
            ("Run app", "python -m streamlit run app.py"),
        ],
        [1.5, 4.8],
    )

    add_heading(doc, "15. How to Decide Cancer or Not")
    add_body(
        doc,
        "The model predicts a lesion class first. For a simple project-level cancer status, "
        "the predicted class can be mapped as follows:",
    )
    add_table(
        doc,
        ["Predicted Class", "Cancer Status in Project"],
        [
            ("mel", "Cancer-risk"),
            ("bcc", "Cancer-risk"),
            ("akiec", "Cancer-risk / pre-cancer or early cancer-related"),
            ("nv", "Likely non-cancer"),
            ("bkl", "Likely non-cancer"),
            ("df", "Likely non-cancer"),
            ("vasc", "Likely non-cancer"),
        ],
        [2.0, 4.3],
    )
    add_body(
        doc,
        "Example: if the prediction is nv with 90% confidence, the model is saying the image "
        "looks like a melanocytic nevus, which is usually a benign mole. This is not the same "
        "as a doctor confirming that there is no cancer.",
    )

    add_heading(doc, "16. Limitations")
    add_bullets(
        doc,
        [
            "The dataset is imbalanced, with many more nv images than some other classes.",
            "The model may over-predict common classes because they dominate the dataset.",
            "Image quality, lighting, angle, and skin tone can affect prediction.",
            "The model is trained on dataset images and may not generalize perfectly to real clinical images.",
            "The system is educational and must not be used as a replacement for a dermatologist.",
        ],
    )

    add_heading(doc, "17. Future Scope")
    add_bullets(
        doc,
        [
            "Use class weighting or oversampling to improve minority-class performance.",
            "Fine-tune deeper layers of MobileNetV2 after initial training.",
            "Compare MobileNetV2 with EfficientNet, ResNet, and DenseNet.",
            "Add Grad-CAM heatmap visualization to show which image regions influenced the prediction.",
            "Deploy the Streamlit app online for demonstration.",
            "Collect dermatologist-verified images for stronger real-world validation.",
        ],
    )

    add_heading(doc, "18. Viva Preparation Questions")
    viva_rows = [
        ("What is the aim of your project?", "To classify skin lesion images using deep learning and show prediction confidence through a web app."),
        ("Which dataset did you use?", "HAM10000 from Kaggle, prepared into train, validation, and test folders."),
        ("How much data was used?", "10,015 images total: 7,009 train, 1,503 validation, and 1,503 test."),
        ("Which algorithm/model did you use?", "MobileNetV2 transfer learning using TensorFlow/Keras."),
        ("Why transfer learning?", "It uses features learned from a large dataset, so training is faster and works better than starting from scratch."),
        ("What does nv mean?", "Melanocytic nevus, usually a benign mole; nv does not normally mean cancer."),
        ("Which classes are cancer-risk?", "mel, bcc, and akiec are treated as cancer-risk or pre-cancer/early cancer-related for this project."),
        ("What accuracy did you get?", "About 74.32% validation accuracy and 95.36% validation AUC."),
        ("Why is nv accuracy high?", "The dataset contains many nv samples, so the model learns that class better than smaller classes."),
        ("Is this a medical diagnosis tool?", "No. It is an educational ML project and should not replace professional medical advice."),
    ]
    add_table(doc, ["Question", "Answer"], viva_rows, [2.4, 3.9])

    add_heading(doc, "19. Conclusion")
    add_body(
        doc,
        "This project demonstrates how a deep learning model can classify skin lesion images "
        "using transfer learning. The system successfully prepares the HAM10000 dataset, trains "
        "a MobileNetV2-based model, saves evaluation reports, and provides a Streamlit app for "
        "interactive prediction. The project is suitable for academic demonstration, while its "
        "limitations show why medical AI systems require careful validation before real-world use.",
    )

    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    output = build_document()
    print(output)
