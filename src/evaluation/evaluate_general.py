
import tensorflow as tf
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from src.utils.config import (
    GENERAL_TEST_DIR,
    GENERAL_CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    GENERAL_MODEL_PATH
)


def evaluate_general_model():

    print("\n===== GENERAL ANIMAL MODEL EVALUATION =====")

    if not GENERAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {GENERAL_MODEL_PATH}"
        )

    # Load test dataset
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        GENERAL_TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=GENERAL_CLASS_NAMES,
        shuffle=False
    )

    # Load best trained model
    model = tf.keras.models.load_model(GENERAL_MODEL_PATH)

    # Predict test images
    predictions = model.predict(test_dataset, verbose=1)

    predicted_labels = np.argmax(predictions, axis=1)

    # Actual labels
    actual_labels = np.concatenate([
        labels.numpy()
        for _, labels in test_dataset
    ])

    # Accuracy
    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    print("\n===== TEST RESULTS =====")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Classification report
    print("\n===== CLASSIFICATION REPORT =====")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=list(range(len(GENERAL_CLASS_NAMES))),
            target_names=GENERAL_CLASS_NAMES,
            zero_division=0
        )
    )

    # Confusion Matrix
    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=list(range(len(GENERAL_CLASS_NAMES)))
    )

    print("\nConfusion Matrix Shape:", matrix.shape)
    print(matrix)

    print("\n===== EVALUATION COMPLETED =====")


if __name__ == "__main__":
    evaluate_general_model()
