# Diabetic Retinopathy Detection & Severity Grading

## Project Overview

This project uses Deep Learning and Computer Vision to detect and classify **Diabetic Retinopathy (DR)** from retinal fundus images.

The goal is to classify retinal images into five severity levels using Convolutional Neural Networks (CNNs) and Transfer Learning.

The project also explores model explainability using **Grad-CAM** to visualize image regions that contribute to the model's predictions.

## Objectives

- Perform Exploratory Data Analysis (EDA) on retinal images.
- Build an image preprocessing pipeline.
- Develop a Custom CNN model.
- Apply Transfer Learning using pretrained CNN architectures.
- Compare models using appropriate classification metrics.
- Evaluate the final model on an independent test set.
- Use Grad-CAM for visual model explainability.

## Dataset

**APTOS 2019 Blindness Detection**

The dataset contains 3,662 retinal fundus images divided into five classes:

| Class | Diagnosis |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

The dataset is imbalanced, with No DR representing approximately 49.3% of the images.

## Project Structure

```text
Diabetic-Retinopathy-Detection/
│
├── data/
│   ├── raw/
│   │   ├── train_images/
│   │   └── train.csv
│   └── processed/
│
├── notebooks/
│   ├── 01_Data_Collection_and_EDA.ipynb
│   ├── 02_Image_Preprocessing.ipynb
│   ├── 03_Custom_CNN.ipynb
│   ├── 04_Transfer_Learning.ipynb
│   ├── 05_Model_Evaluation.ipynb
│   └── 06_Grad_CAM.ipynb
│
├── models/
├── reports/
│   └── gradcam/
│
├── app/
├── requirements.txt
└── README.md
```

## Methodology

1. Data Collection and Exploratory Data Analysis
2. Image Preprocessing and Stratified Data Splitting
3. Custom CNN Development
4. Transfer Learning and Fine-Tuning
5. Model Evaluation and Comparison
6. Grad-CAM Explainability

## Models

The following architectures were investigated:

- Custom CNN
- ResNet50 Feature Extraction
- ResNet50 Fine-Tuning
- DenseNet121 Feature Extraction
- DenseNet121 Fine-Tuning
- EfficientNetB0 Feature Extraction

## Evaluation Metrics

Models were evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Quadratic Weighted Kappa (QWK)
- Confusion Matrix

## Best Model — ResNet50 Fine-Tuning

The ResNet50 Fine-Tuned model achieved the strongest overall test performance.

| Metric | Test Result |
|---|---:|
| Accuracy | 77.27% |
| Macro F1-score | 58.33% |
| Weighted F1-score | 76.97% |
| Quadratic Weighted Kappa | 0.8413 |

The model performed particularly well in identifying No DR and Moderate DR, while the minority severity classes remained more challenging.

## Explainability — Grad-CAM

Grad-CAM was applied to visualize the image regions that influence the model's predictions.

The generated visualizations are saved in:

```text
reports/gradcam/
```

These heatmaps provide a qualitative view of model attention and do not establish clinical validity.

## Limitations

- The dataset is relatively small.
- The class distribution is imbalanced.
- Performance varies across severity classes.
- The model has not been clinically validated.
- Predictions should not be used for medical diagnosis or treatment decisions.

## Disclaimer

This project is developed for educational and research purposes only. It is not a clinically validated diagnostic system and must not replace professional medical evaluation.

## Future Improvements

- Experiment with additional pretrained architectures.
- Improve minority-class recognition.
- Explore advanced image preprocessing techniques.
- Develop an interactive web application for demonstration.
- Evaluate generalization on an independent retinal image dataset.

## Technologies Used

Python, TensorFlow, Keras, NumPy, Pandas, Matplotlib, Seaborn, OpenCV, Scikit-learn, and Jupyter Notebook.