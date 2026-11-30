
import tensorflow as tf
import numpy as np

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from src.model.general_model import build_general_model

from src.utils.config import (
    GENERAL_TRAIN_DIR,
    GENERAL_VALIDATION_DIR,
    GENERAL_CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    GENERAL_EPOCHS,
    MODEL_DIR,
    GENERAL_MODEL_PATH
)


def train_general_model():

    print("\n===== GENERAL ANIMAL MODEL TRAINING =====")

    # 1. Verify dataset directories
    for directory in [GENERAL_TRAIN_DIR, GENERAL_VALIDATION_DIR]:
        if not directory.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {directory}"
            )

        missing = [
            name for name in GENERAL_CLASS_NAMES
            if not (directory / name).is_dir()
        ]

        if missing:
            raise ValueError(
                f"Missing class folders in {directory}: {missing}"
            )

    # 2. Load training dataset
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        GENERAL_TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=GENERAL_CLASS_NAMES,
        shuffle=True,
        seed=42
    )

    # 3. Load validation dataset
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        GENERAL_VALIDATION_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=GENERAL_CLASS_NAMES,
        shuffle=False
    )

    # 4. Calculate class weights from actual image counts
    image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    class_counts = []

    for class_name in GENERAL_CLASS_NAMES:
        count = sum(
            1 for path in (GENERAL_TRAIN_DIR / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in image_extensions
        )

        if count == 0:
            raise ValueError(f"No training images found: {class_name}")

        class_counts.append(count)

    labels = np.repeat(
        np.arange(len(GENERAL_CLASS_NAMES)),
        class_counts
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(GENERAL_CLASS_NAMES)),
        y=labels
    )

    class_weights = {
        index: float(weight)
        for index, weight in enumerate(weights)
    }

    print("\nTraining image counts:")
    for name, count in zip(GENERAL_CLASS_NAMES, class_counts):
        print(f"{name}: {count}")

    # 5. Optimize data loading
    AUTOTUNE = tf.data.AUTOTUNE

    train_dataset = train_dataset.prefetch(AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(AUTOTUNE)

    # 6. Build model
    model = build_general_model(
        num_classes=len(GENERAL_CLASS_NAMES)
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 7. Callbacks
    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(GENERAL_MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max"
        )
    ]

    # 8. Start training
    print("\nStarting General Animal Model Training...\n")

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=GENERAL_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )

    print("\n===== TRAINING COMPLETED =====")
    print(f"Model saved at: {GENERAL_MODEL_PATH}")

    return history


if __name__ == "__main__":
    train_general_model()
