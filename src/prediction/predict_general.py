import tensorflow as tf
import numpy as np
from pathlib import Path

from src.utils.config import (
    GENERAL_MODEL_PATH,
    GENERAL_CLASS_NAMES,
    IMAGE_SIZE
)

# Load model only once
general_model = None

# Minimum confidence threshold (60%)
MIN_CONFIDENCE = 0.60


def predict_general_animal(image_path):

    global general_model

    image_path = Path(image_path)

    # Check image file
    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Check trained model
    if not GENERAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            "General animal model is not trained yet."
        )

    # Load model
    if general_model is None:
        general_model = tf.keras.models.load_model(
            GENERAL_MODEL_PATH
        )

    # Load and preprocess image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = tf.keras.utils.img_to_array(image)

    batch = np.expand_dims(image_array, axis=0)

    # Model prediction
    predictions = general_model.predict(
        batch,
        verbose=0
    )[0]

    # Get highest prediction
    predicted_index = int(np.argmax(predictions))

    confidence = float(predictions[predicted_index])

    label = GENERAL_CLASS_NAMES[predicted_index]

    # Check confidence threshold
    if confidence < MIN_CONFIDENCE:

        return (
            "Not an animal image or no matching animal found",
            confidence
        )

    # Return animal name and confidence
    return label, confidence