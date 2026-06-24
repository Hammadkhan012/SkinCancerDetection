# Skin Cancer Detection Using Machine Learning

## Abstract

Skin cancer is one of the most common forms of cancer, and early detection can improve treatment outcomes. This project implements a machine learning system that classifies skin lesion images using transfer learning. A pre-trained MobileNetV2 convolutional neural network is adapted for lesion classification, and the trained model is deployed through a Streamlit web application for easy demonstration.

## Problem Statement

Manual inspection of skin lesions requires expert medical knowledge and may not be accessible to everyone. The goal of this project is to build an educational decision-support system that can classify lesion images and show prediction confidence using a trained deep learning model.

## Objectives

- Prepare an image dataset with separate training, validation, and test folders.
- Train a convolutional neural network using transfer learning.
- Evaluate the model using accuracy, AUC, classification report, and confusion matrix.
- Build a web interface where users can upload an image and view predictions.
- Document the limitations and future improvements of the system.

## Methodology

1. Collect a labeled skin lesion image dataset.
2. Split the dataset into training, validation, and test sets.
3. Resize images to 224 x 224 pixels.
4. Apply data augmentation during training.
5. Use MobileNetV2 as the feature extractor.
6. Train a custom classification head on top of the pre-trained network.
7. Save the best model and class names.
8. Deploy the model through Streamlit.

## System Architecture

```text
Image Dataset
    |
Preprocessing and Augmentation
    |
MobileNetV2 Transfer Learning Model
    |
Classification Layer
    |
Prediction + Confidence Score
    |
Streamlit User Interface
```

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- NumPy
- Pandas
- Matplotlib
- scikit-learn

## Evaluation Metrics

- Accuracy
- AUC
- Classification report
- Confusion matrix
- Training and validation loss curves

## Limitations

This project depends strongly on dataset quality, image lighting, camera angle, and class balance. It is intended only for academic and educational use. It must not be used as a replacement for medical diagnosis by a qualified dermatologist.

## Future Scope

- Use a larger dermatologist-verified dataset.
- Add Grad-CAM visualization to highlight lesion regions.
- Compare MobileNetV2 with EfficientNet and ResNet.
- Add patient history fields for research use.
- Deploy the application to a cloud platform.
