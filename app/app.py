import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import hashlib

from pathlib import Path
from PIL import Image, ImageOps

from utils import (
    load_model,
    load_gradcam_model,
    predict_image,
    generate_gradcam,
    CLASS_NAMES
)


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetinaAI | Diabetic Retinopathy",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT_DIR = Path(__file__).resolve().parent.parent


# =========================================================
# DARK THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #0B0F14;
    color: #E8EDF3;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #0B0F14;
}

[data-testid="stHeader"] {
    background: rgba(11, 15, 20, 0.95);
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #F1F5F9 !important;
    font-weight: 700 !important;
}

p, li, label {
    color: #CBD5E1;
}

[data-testid="stMarkdownContainer"] p {
    color: #CBD5E1;
}

[data-testid="stCaptionContainer"],
small {
    color: #94A3B8 !important;
}

[data-testid="stSidebar"] {
    background: #151B23;
    border-right: 1px solid #283341;
}

[data-testid="stSidebar"] > div:first-child {
    background: #151B23;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p {
    color: #F1F5F9 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border-radius: 10px;
    padding: 10px 12px;
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #222D3A;
}

[data-testid="stMetric"] {
    background: #171F2A;
    border: 1px solid #293646;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #AAB7C7 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 700;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #151D27;
    border: 1px solid #293646;
    border-radius: 14px;
}

.stButton > button {
    background: #14B8A6;
    color: #06201D !important;
    border: 1px solid #14B8A6;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #2DD4BF;
    border-color: #2DD4BF;
    color: #06201D !important;
}

.stButton > button:focus {
    box-shadow: 0 0 0 2px #0B0F14, 0 0 0 4px #2DD4BF;
}

[data-testid="stFileUploader"] {
    background: #151D27;
    border: 1px solid #293646;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stFileUploader"] section {
    background: #1B2633 !important;
    border: 1px dashed #526477 !important;
    border-radius: 10px;
}

[data-testid="stFileUploader"] section * {
    color: #E2E8F0 !important;
}

[data-testid="stFileUploader"] button {
    background: #E2E8F0 !important;
    color: #17212D !important;
    border: none !important;
}

[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background: #1B2633 !important;
    color: #F1F5F9 !important;
    border-color: #3A4A5D !important;
}

[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    color: #F1F5F9 !important;
}

[data-baseweb="select"] * {
    color: #F1F5F9 !important;
}

[data-testid="stDataFrame"] {
    background: #151D27;
    border: 1px solid #293646;
    border-radius: 12px;
}

[data-baseweb="tab-list"] {
    background: #151D27;
    border-radius: 10px;
}

button[data-baseweb="tab"] {
    color: #AAB7C7 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #2DD4BF !important;
    border-bottom-color: #2DD4BF !important;
}

[data-testid="stAlert"] {
    background: #172330;
    border: 1px solid #33485B;
    color: #E2E8F0;
    border-radius: 12px;
}

[data-testid="stAlert"] p {
    color: #E2E8F0 !important;
}

hr {
    border-color: #293646;
}

[data-testid="stImage"] img {
    border-radius: 12px;
}

a {
    color: #2DD4BF !important;
}

[data-testid="stCheckbox"] label {
    color: #E2E8F0 !important;
}

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #0B0F14;
}

::-webkit-scrollbar-thumb {
    background: #354354;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# REUSABLE HELPERS
# =========================================================

def section_title(title, description=None):
    st.subheader(title)

    if description:
        st.caption(description)


def dark_card(title, description):
    with st.container(border=True):
        st.markdown(f"### {title}")
        st.write(description)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("# 👁️ RetinaAI")
    st.caption("Diabetic Retinopathy Detection")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Home", "Prediction", "Project Report"],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DEEP LEARNING PROJECT")
    st.caption("APTOS 2019 Dataset")
    st.caption("ResNet50 Fine-Tuning")


# =========================================================
# HOME
# =========================================================

if page == "Home":

    st.title("Diabetic Retinopathy Detection")

    st.markdown(
        "AI-powered retinal image classification using deep learning."
    )

    st.caption(
        "A five-class grading system built with the APTOS 2019 dataset."
    )

    st.divider()

    section_title("Project Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Images", "3,662")
    c2.metric("Classes", "5")
    c3.metric("Test Accuracy", "77.27%")
    c4.metric("QWK Score", "0.8413")

    st.write("")

    section_title("Best Performing Model")

    with st.container(border=True):

        st.markdown("### ResNet50 — Fine-Tuned")

        st.write(
            "The fine-tuned ResNet50 achieved the strongest "
            "overall test performance among the evaluated models."
        )

        a, b, c = st.columns(3)

        a.metric("Accuracy", "77.27%")
        b.metric("Macro F1", "58.33%")
        c.metric("Weighted F1", "76.97%")

        st.metric("Quadratic Weighted Kappa", "0.8413")

    st.write("")

    section_title("Retinopathy Severity Grades")

    grades = [
        ("Grade 0", "No Diabetic Retinopathy"),
        ("Grade 1", "Mild Retinopathy"),
        ("Grade 2", "Moderate Retinopathy"),
        ("Grade 3", "Severe Retinopathy"),
        ("Grade 4", "Proliferative Diabetic Retinopathy")
    ]

    cols = st.columns(5)

    for col, (grade, name) in zip(cols, grades):

        with col:
            with st.container(border=True):
                st.markdown(f"**{grade}**")
                st.caption(name)

    st.write("")

    with st.container(border=True):

        st.markdown("### About This Project")

        st.write(
            "This project explores the use of convolutional neural "
            "networks and transfer learning to classify diabetic "
            "retinopathy severity from retinal fundus images."
        )

        st.write(
            "It includes data preprocessing, model comparison, "
            "test evaluation, and Grad-CAM explainability."
        )

    st.caption(
        "For educational and research purposes only. "
        "This application is not a medical diagnostic tool."
    )


# =========================================================
# PREDICTION
# =========================================================

elif page == "Prediction":

    st.title("Retinal Image Prediction")

    st.caption(
        "Upload a retinal fundus image to predict its severity grade."
    )

    st.divider()

    section_title(
        "Upload Retinal Image",
        "Supported formats: JPG, JPEG, PNG"
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Upload a retinal fundus image.",
        key="retinal_image_uploader"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_id = hashlib.md5(
            image_bytes
        ).hexdigest()

        if st.session_state.get("image_id") != image_id:

            for key in [
                "prediction_result",
                "gradcam_heatmap",
                "gradcam_overlay",
                "prediction_filename"
            ]:
                st.session_state.pop(key, None)

            st.session_state["image_id"] = image_id

        try:

            image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(image).convert("RGB")

            st.write("")

            col1, col2 = st.columns([1.2, 1])

            with col1:

                st.image(
                    image,
                    caption="Uploaded Retinal Image",
                    use_container_width=True
                )

            with col2:

                with st.container(border=True):

                    st.markdown("### Image Information")

                    st.write(f"**File:** {uploaded_file.name}")

                    st.write(
                        f"**Dimensions:** {image.width} × {image.height}"
                    )

                    st.write("**Format:** RGB")

                    st.caption(
                        "The image will be resized to 224 × 224 "
                        "before model inference."
                    )

            st.write("")

            if st.button(
                "Analyze Image",
                use_container_width=True,
                key="analyze_image"
            ):

                try:

                    with st.spinner("Analyzing retinal image..."):

                        model = load_model()

                        result = predict_image(
                            model,
                            image
                        )

                    st.session_state["prediction_result"] = result

                    st.session_state["prediction_filename"] = (
                        uploaded_file.name
                    )

                    st.session_state["gradcam_heatmap"] = None
                    st.session_state["gradcam_overlay"] = None

                    try:

                        with st.spinner("Generating Grad-CAM..."):

                            grad_model = load_gradcam_model()

                            heatmap, overlay = generate_gradcam(
                                image,
                                grad_model,
                                result["class_id"]
                            )

                        st.session_state["gradcam_heatmap"] = heatmap
                        st.session_state["gradcam_overlay"] = overlay

                    except Exception as error:

                        st.warning(
                            f"Prediction succeeded, but Grad-CAM "
                            f"could not be generated: {error}"
                        )

                except Exception as error:

                    st.error(f"Analysis failed: {error}")

        except Exception as error:

            st.error(
                f"Could not open the uploaded image: {error}"
            )

    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        st.divider()

        section_title("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Severity",
            result["class_name"]
        )

        col2.metric(
            "Model Confidence",
            f"{result['confidence'] * 100:.2f}%"
        )

        st.caption(
            "Confidence represents the model's predicted class "
            "probability, not clinical certainty."
        )

        st.caption(
            f"Analyzed image: "
            f"{st.session_state.get('prediction_filename', '')}"
        )

        st.write("")

        section_title("Class Probabilities")

        probability_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Probability": result["probabilities"]
        })

        probability_df["Probability"] *= 100

        st.bar_chart(
            probability_df.set_index("Class"),
            horizontal=True
        )

        st.divider()

        section_title(
            "Grad-CAM Explainability",
            "Highlighted regions indicate image areas that influenced "
            "the model prediction."
        )

        heatmap = st.session_state.get("gradcam_heatmap")
        overlay = st.session_state.get("gradcam_overlay")

        if heatmap is not None and overlay is not None:

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    heatmap,
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

            with col2:

                st.image(
                    overlay,
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

        else:

            st.info(
                "Grad-CAM visualization is not available "
                "for this prediction."
            )

        st.write("")

        if st.button(
            "Clear Prediction",
            key="clear_prediction"
        ):

            for key in [
                "prediction_result",
                "gradcam_heatmap",
                "gradcam_overlay",
                "prediction_filename",
                "image_id"
            ]:
                st.session_state.pop(key, None)

            st.rerun()

    st.divider()

    st.info(
        "This prediction is generated by an experimental AI model. "
        "It should not be used for medical diagnosis or treatment decisions."
    )


# =========================================================
# PROJECT REPORT
# =========================================================

elif page == "Project Report":

    st.title("Project Report")

    st.caption(
        "Diabetic Retinopathy Detection Using Deep Learning"
    )

    st.divider()

    # DATASET

    section_title("01 — Dataset")

    st.write(
        "The project uses the APTOS 2019 Blindness Detection dataset."
    )

    dataset_df = pd.DataFrame({
        "Description": [
            "Total Images",
            "Number of Classes",
            "Training Images",
            "Validation Images",
            "Testing Images",
            "Image Dimensions"
        ],
        "Value": [
            "3,662",
            "5",
            "2,563",
            "549",
            "550",
            "224 × 224 RGB"
        ]
    })

    st.dataframe(
        dataset_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # METHODOLOGY

    section_title("02 — Methodology")

    methodology = [
        "Data Collection and Exploratory Data Analysis",
        "Image Preprocessing and Stratified Data Splitting",
        "Data Augmentation",
        "Custom CNN Development",
        "Transfer Learning and Fine-Tuning",
        "EfficientNetB3 Feature Extraction and Fine-Tuning",
        "Model Evaluation and Comparison",
        "Grad-CAM Explainability"
    ]

    for item in methodology:
        st.markdown(f"- {item}")

    st.divider()

    # VALIDATION MODEL COMPARISON

    section_title("03 — Model Comparison")

    st.caption(
        "Validation-set results used for model comparison and selection."
    )

    comparison_df = pd.DataFrame({
        "Model": [
            "ResNet50 Feature Extraction",
            "ResNet50 Fine-Tuning",
            "DenseNet121 Feature Extraction",
            "DenseNet121 Fine-Tuning",
            "EfficientNetB0 Feature Extraction",
            "EfficientNetB3 Feature Extraction",
            "EfficientNetB3 Fine-Tuning"
        ],
        "Accuracy": [
            0.7413, 0.7796, 0.7650, 0.7632,
            0.7158, 0.7668, 0.7632
        ],
        "Macro F1": [
            0.5913, 0.6133, 0.5879, 0.6145,
            0.5671, 0.5981, 0.5974
        ],
        "Weighted F1": [
            0.7450, 0.7739, 0.7649, 0.7660,
            0.7209, 0.7630, 0.7631
        ],
        "QWK": [
            0.8051, 0.8385, 0.8181, 0.8304,
            0.7920, 0.8182, 0.8398
        ]
    })

    st.dataframe(
        comparison_df.style.format({
            "Accuracy": "{:.2%}",
            "Macro F1": "{:.4f}",
            "Weighted F1": "{:.4f}",
            "QWK": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # FINAL TEST RESULTS

    section_title("04 — Final Test Results")

    st.markdown("### Selected Model: ResNet50 Fine-Tuned")

    st.caption(
        "Final results on the held-out test set."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", "77.27%")
    c2.metric("Macro F1", "58.33%")
    c3.metric("Weighted F1", "76.97%")
    c4.metric("QWK", "0.8413")

    st.markdown("### Final Test Comparison")

    test_comparison_df = pd.DataFrame({
        "Model": [
            "ResNet50 Fine-Tuning",
            "EfficientNetB3 Fine-Tuning"
        ],
        "Accuracy": [
            0.7727, 0.7673
        ],
        "Macro F1": [
            0.5833, 0.5794
        ],
        "Weighted F1": [
            0.7697, 0.7647
        ],
        "QWK": [
            0.8413, 0.8191
        ]
    })

    st.dataframe(
        test_comparison_df.style.format({
            "Accuracy": "{:.2%}",
            "Macro F1": "{:.4f}",
            "Weighted F1": "{:.4f}",
            "QWK": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # CLASSIFICATION REPORT

    section_title("05 — ResNet50 Classification Report")

    classification_df = pd.DataFrame({
        "Class": [
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative"
        ],
        "Precision": [
            0.9632, 0.4583, 0.7000, 0.3529, 0.4722
        ],
        "Recall": [
            0.9668, 0.3929, 0.7467, 0.4138, 0.3864
        ],
        "F1-Score": [
            0.9650, 0.4231, 0.7226, 0.3810, 0.4250
        ],
        "Support": [
            271, 56, 150, 29, 44
        ]
    })

    st.dataframe(
        classification_df.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # CONFUSION MATRIX

    section_title("06 — Confusion Matrix")

    confusion_matrix = np.array([
        [262, 6, 2, 1, 0],
        [1, 22, 25, 6, 2],
        [0, 13, 112, 12, 13],
        [0, 1, 8, 12, 8],
        [0, 6, 13, 8, 17]
    ])

    fig, ax = plt.subplots(figsize=(9, 6))

    fig.patch.set_facecolor("#151D27")
    ax.set_facecolor("#151D27")

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="crest",
        xticklabels=[
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative"
        ],
        yticklabels=[
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative"
        ],
        linewidths=0.5,
        linecolor="#293646",
        ax=ax
    )

    ax.set_xlabel("Predicted Label", color="#E8EDF3")
    ax.set_ylabel("Actual Label", color="#E8EDF3")

    ax.set_title(
        "ResNet50 Test Confusion Matrix",
        color="#F1F5F9",
        pad=15
    )

    ax.tick_params(colors="#CBD5E1")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # GRAD-CAM

    section_title(
        "07 — Grad-CAM Explainability",
        "Visual examples from the test dataset."
    )

    gradcam_folder = ROOT_DIR / "reports" / "gradcam"

    gradcam_images = [
        ("03137.png_gradcam.png", "No Diabetic Retinopathy"),
        ("02913.png_gradcam.png", "Mild Retinopathy"),
        ("01958.png_gradcam.png", "Moderate Retinopathy"),
        ("00087.png_gradcam.png", "Severe Retinopathy"),
        ("00815.png_gradcam.png", "Proliferative Retinopathy")
    ]

    found_gradcam = False

    for filename, class_name in gradcam_images:

        image_path = gradcam_folder / filename

        if image_path.exists():

            found_gradcam = True

            with st.container(border=True):

                st.markdown(f"**{class_name}**")

                st.image(
                    str(image_path),
                    use_container_width=True
                )

    if not found_gradcam:

        st.info(
            "Grad-CAM example images were not found in reports/gradcam/."
        )

    st.divider()

    # OBSERVATIONS

    section_title("08 — Key Observations")

    observations = [
        "ResNet50 Fine-Tuning achieved the best overall test performance.",
        "The model achieved a QWK score of 0.8413.",
        "The No DR class achieved the strongest classification performance.",
        "Mild and Severe classes remain challenging.",
        "Proliferative DR has relatively low recall.",
        "EfficientNetB3 provided competitive but lower test performance."
    ]

    for item in observations:
        st.markdown(f"- {item}")

    st.divider()

    # LIMITATIONS

    section_title("09 — Limitations")

    limitations = [
        "Imbalanced class distribution.",
        "Limited images in minority classes.",
        "Different performance levels across severity grades.",
        "The model has not been clinically validated.",
        "Grad-CAM visualizations do not establish clinical validity."
    ]

    for item in limitations:
        st.markdown(f"- {item}")

    st.divider()

    # CONCLUSION

    section_title("10 — Conclusion")

    st.write(
        "This project developed a five-class deep learning system "
        "for diabetic retinopathy grading using retinal fundus images. "
        "ResNet50 Fine-Tuning achieved the best overall test results, "
        "with 77.27% accuracy and a 0.8413 Quadratic Weighted Kappa. "
        "EfficientNetB3 was also investigated as an alternative "
        "architecture but did not outperform ResNet50."
    )

    st.info(
        "Medical Disclaimer: This project is intended for educational "
        "and research purposes only. It is not a substitute for "
        "professional medical advice, diagnosis, or treatment."
    )

    st.caption(
        "RetinaAI | Diabetic Retinopathy Detection | APTOS 2019"
    )
