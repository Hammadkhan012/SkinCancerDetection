# Project Completion Checklist

Last checked: 2026-06-29

## Completed

- Streamlit app exists at `app.py`.
- Trained 7-class model exists at `models/skin_cancer_model.keras`.
- Class labels exist at `models/class_names.txt`.
- HAM10000-style dataset folders exist under `dataset/train`, `dataset/val`, and `dataset/test`.
- Evaluation outputs exist in `reports/classification_report.txt` and `reports/confusion_matrix.txt`.
- Project report files exist in `reports/Skin_Cancer_Detection_Project_Report.docx` and `reports/Skin_Cancer_Detection_Project_Report.pdf`.
- App download summary now uses the selected ABCDE checklist values.

## Remaining Optional Improvement

- The clinical binary cancer-risk model is not present at `models/cancer_binary_model.keras`.
- Because that binary model is missing, the app correctly warns that clinical or phone photos should be treated as inconclusive instead of pretending the 7-class dermoscopy model is a safe cancer/non-cancer decision.

## Run The App

```powershell
cd "C:\Users\mohdh\.vscode\SkinCancerDetection"
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Optional: Train Binary Cancer-Risk Model

```powershell
cd "C:\Users\mohdh\.vscode\SkinCancerDetection"
.\.venv\Scripts\python.exe train_binary_cancer.py --prepare --epochs 15
```

For better accuracy without using local CPU, use the Colab workflow in `COLAB_ADVANCED_TRAINING_GUIDE.md`.
