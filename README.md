# Skin Cancer Detection Using Machine Learning

This is a major-project starter for skin lesion classification using transfer learning with MobileNetV2, TensorFlow, and a Streamlit web interface.

## Features

- Train an image classifier from folders of labeled skin lesion images.
- Use transfer learning for better accuracy with less training time.
- Save the trained model and class labels.
- Predict from the command line.
- Run a simple Streamlit web app for demonstrations.
- Generate training curves, classification report, and confusion matrix.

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
streamlit run app.py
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

For better training without using your CPU, use Google Colab and run:

```text
colab_advanced_training.py
```

Read the full guide:

```text
COLAB_ADVANCED_TRAINING_GUIDE.md
```

After `models/cancer_binary_model.keras` exists, the Streamlit app automatically uses it for the cancer-risk percentage.
