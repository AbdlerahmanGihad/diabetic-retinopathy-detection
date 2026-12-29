
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from PIL import Image, ImageOps
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "resnet50_finetuned_best.keras"

IMG_SIZE = 224

CLASS_NAMES = [
    "No Diabetic Retinopathy",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


def prepare_image(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    return image


def preprocess_image(image):
    image = prepare_image(image)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    return np.expand_dims(image_array, axis=0)


def predict_image(model, image):
    processed_image = preprocess_image(image)

    probabilities = model.predict(
        processed_image,
        verbose=0
    )[0]

    probabilities = np.asarray(
        probabilities,
        dtype=np.float32
    )

    predicted_class = int(np.argmax(probabilities))

    return {
        "class_id": predicted_class,
        "class_name": CLASS_NAMES[predicted_class],
        "confidence": float(probabilities[predicted_class]),
        "probabilities": probabilities
    }


@st.cache_resource
def load_gradcam_model():
    model = load_model()

    base_model = model.get_layer("resnet50")

    last_conv_layer = base_model.get_layer(
        "conv5_block3_out"
    )

    base_index = model.layers.index(base_model)

    x = base_model.output

    for layer in model.layers[base_index + 1:]:
        x = layer(x)

    return tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            x
        ]
    )


def generate_gradcam(image, grad_model, predicted_class):
    image_array = preprocess_image(image)

    # Grad-CAM starts directly at the ResNet50 backbone input.
    # Therefore, apply the same ResNet50 preprocessing expected
    # at that point in the original model.
    processed_image = tf.keras.applications.resnet50.preprocess_input(
        tf.convert_to_tensor(image_array)
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            processed_image,
            training=False
        )

        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Could not calculate Grad-CAM gradients."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    heatmap = cv2.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE)
    )

    original_image = prepare_image(image)
    original_array = np.asarray(original_image)

    heatmap_uint8 = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_array,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    return heatmap_color, overlay
