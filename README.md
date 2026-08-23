# AI-Based Skin Lesion Classification and Cancer-Risk Screening System

This is a BTech CSE final-year major project for dermoscopic skin lesion classification using transfer learning, TensorFlow, and a Streamlit dashboard. The system predicts HAM10000 lesion classes and groups selected classes into a cancer-risk screening output.

## Features

- Train an image classifier from folders of labeled skin lesion images.
- Use transfer learning for better accuracy with less training time.
- Save the trained model and class labels.
- Predict from the command line.
- Run a professional Streamlit dashboard for project demonstrations.
- Generate training curves, classification report, and confusion matrix.
- Show top-3 predictions, cancer-risk grouping, image quality checks, ABCDE awareness, and downloadable reports.

## Project Structure

```text
SkinCancerDetection/
  app.py
  predict.py
  train.py
  requirements.txt
  dataset/
    train/
    val/
    test/
  models/
  reports/
    figures/
```

## Dataset Format

Place images in one folder per class:

```text
dataset/train/benign/*.jpg
dataset/train/malignant/*.jpg
dataset/val/benign/*.jpg
dataset/val/malignant/*.jpg
dataset/test/benign/*.jpg
dataset/test/malignant/*.jpg
```

You can also use multi-class datasets such as HAM10000 by naming the folders after each lesion type.

## Prepare HAM10000 Kaggle ZIP

If you downloaded the HAM10000 Kaggle archive, prepare it automatically:

```powershell
python prepare_ham10000.py "C:\Users\mohdh\Downloads\archive (1).zip"
```

This creates seven diagnosis folders under `dataset/train`, `dataset/val`, and `dataset/test`:

```text
akiec, bcc, bkl, df, mel, nv, vasc
```

## Setup

Use Python 3.11 or Python 3.12 for TensorFlow compatibility. If `.venv` points to a Python version that was removed from the computer, recreate the virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

```powershell
python train.py --epochs 10 --batch-size 32
```

The trained model will be saved to:

```text
models/skin_cancer_model.keras
```

## Predict From Terminal

```powershell
python predict.py path\to\image.jpg
```

## Run Web App

```powershell
cd "C:\Users\mohdh\.vscode\SkinCancerDetection"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Deploy Live

Use Streamlit Community Cloud or Render for this project. Vercel is not recommended because this is a Streamlit app, not a Flask/FastAPI serverless app.

Read:

```text
DEPLOYMENT.md
```

## Realistic Model Scope

This project is trained for HAM10000-style dermoscopic lesion images. It can classify seven skin-lesion categories and group `akiec`, `bcc`, and `mel` as cancer-risk classes.

It should not be presented as a guaranteed detector for every random skin image from the internet or every phone-camera image. For a major-project demo, use dermoscopic lesion images and present the system as educational screening support, not as a medical diagnosis.

Recommended viva statement:

```text
This project uses transfer learning to classify dermoscopic skin lesion images into seven HAM10000 categories and provides cancer-risk screening support by grouping high-risk lesion classes. It is intended as an educational decision-support system, not a replacement for dermatologist diagnosis.
```

Read the full explanation in:

```text
MODEL_SCOPE_AND_ACCURACY_GUIDE.md
```

## Major Project Notes

Suggested report chapters:

1. Introduction
2. Problem Statement
3. Literature Review
4. Dataset Description
5. Methodology
6. Model Architecture
7. Implementation
8. Results and Evaluation
9. Limitations
10. Future Scope

Important limitation: this project is for educational screening support only and must not be presented as a replacement for professional medical diagnosis.

## Accuracy Upgrade: Binary Cancer-risk Model

The original 7-class HAM10000 model can predict `nv` too often because the dataset is imbalanced. For better cancer-risk detection, train a binary model:

```text
cancer_risk = akiec, bcc, mel
non_cancer = bkl, df, nv, vasc
```

Local training command:

```powershell
cd "C:\Users\mohdh\.vscode\SkinCancerDetection"
.\.venv\Scripts\python.exe train_binary_cancer.py --prepare --epochs 15
```

Stronger local training command:

```powershell
cd "C:\Users\mohdh\.vscode\SkinCancerDetection"
.\.venv\Scripts\python.exe train_binary_cancer.py --prepare --epochs 20 --fine-tune-epochs 10 --batch-size 16
```

For better training without using your CPU, use Google Colab and run:

```text
colab_advanced_training.py
```

Read the full guide:

```text
COLAB_ADVANCED_TRAINING_GUIDE.md
```

After `models/cancer_binary_model.keras` exists, the Streamlit app automatically uses it for the cancer-risk percentage.
