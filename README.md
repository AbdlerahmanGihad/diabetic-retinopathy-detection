# Diabetic Retinopathy Detection & Severity Grading

## Project Overview

This project uses Deep Learning and Computer Vision to classify diabetic retinopathy (DR) severity from retinal fundus images.

The five-class classification task uses the APTOS 2019 Blindness Detection dataset. The project also includes Grad-CAM visualizations to inspect image regions that influence model predictions.

**This is an educational and research prototype, not a clinically validated diagnostic system.**

## Dataset

**APTOS 2019 Blindness Detection**

- Total images: 3,662
- Classes: 5
- Training split: 2,563 images
- Validation split: 549 images
- Test split: 550 images
- Input size: 224 × 224 RGB

| Class | Diagnosis |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative Diabetic Retinopathy |

The data was split using stratification to preserve class proportions.

## Methodology

1. Data collection and exploratory data analysis.
2. Image preprocessing and stratified train/validation/test splitting.
3. Data augmentation.
4. Custom CNN development.
5. Transfer learning and fine-tuning.
6. Model comparison and evaluation.
7. Grad-CAM explainability.

## Models Evaluated

- Custom CNN
- ResNet50 — Feature Extraction and Fine-Tuning
- DenseNet121 — Feature Extraction and Fine-Tuning
- EfficientNetB0 — Feature Extraction
- EfficientNetB3 — Feature Extraction and Fine-Tuning

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Quadratic Weighted Kappa (QWK)
- Confusion Matrix

## Final Model — ResNet50 Fine-Tuning

The selected model was evaluated on the held-out test set.

| Metric | Test Result |
|---|---:|
| Accuracy | 77.27% |
| Macro F1-score | 58.33% |
| Weighted F1-score | 76.97% |
| Quadratic Weighted Kappa | 0.8413 |

Performance varies across severity grades, with minority classes remaining more challenging.

## Explainability — Grad-CAM

Grad-CAM generates heatmaps and overlays to visualize image regions that influence the model's prediction. These visualizations are qualitative and do not establish clinical validity.

Example visualizations are stored in `reports/gradcam/`.

## Streamlit Application

The web application allows users to upload a retinal fundus image and view:
- Predicted severity class and class probabilities.
- Grad-CAM heatmap and overlay, when available.
- Dataset, methodology, model comparison, and test evaluation details.

**Live App:** https://diabetic-retinopathy-detection-bgppnzubxkfgpfjv2ky5c7.streamlit.app/

## Model Hosting

The trained ResNet50 model is hosted on Hugging Face and downloaded by the application at runtime using `huggingface_hub`.

**Hugging Face Model:** https://huggingface.co/abdelrahmanjehad/diabetic-retinopathy-resnet50

The model file is not stored in the Git repository. The application retrieves `resnet50_finetuned_best.keras` from the public model repository.

## Project Structure

```text
Diabetic-Retinopathy-Detection/
├── app/
│   ├── app.py
│   └── utils.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_Data_Collection_and_EDA.ipynb
│   ├── 02_Image_Preprocessing.ipynb
│   ├── 03_Custom_CNN.ipynb
│   ├── 04_Transfer_Learning.ipynb
│   ├── 05_Model_Evaluation.ipynb
│   ├── 06_Grad_CAM.ipynb
│   └── 07_Improved_Model_EfficientNetB3.ipynb
├── reports/
│   └── gradcam/
├── .gitignore
├── requirements.txt
└── README.md
```

## Technologies Used

Python, TensorFlow, Keras, Streamlit, Hugging Face Hub, NumPy, Pandas, Matplotlib, Seaborn, OpenCV, Pillow, Scikit-learn, and Jupyter Notebook.

## Limitations

- The dataset is relatively small and class-imbalanced.
- Performance differs across severity classes.
- The model has not been clinically validated.
- Grad-CAM does not prove that a prediction is medically correct.
- Predictions must not be used for diagnosis or treatment decisions.

## Disclaimer

This project is intended for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.
