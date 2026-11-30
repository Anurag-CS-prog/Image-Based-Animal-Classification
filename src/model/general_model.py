
import tensorflow as tf
from tensorflow.keras import layers, models

from src.utils.config import (
    GENERAL_CLASS_NAMES,
    IMAGE_SIZE,
)


def build_general_model(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    num_classes=None
):
    """
    Build a multi-class animal classification model
    using MobileNetV2 Transfer Learning.
    """

    if num_classes is None:
        num_classes = len(GENERAL_CLASS_NAMES)

    if num_classes != len(GENERAL_CLASS_NAMES):
        raise ValueError(
            "num_classes must match GENERAL_CLASS_NAMES"
        )

    # 1. Data Augmentation
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="general_data_augmentation")

    # 2. Pretrained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    # 3. Model Input
    inputs = layers.Input(shape=input_shape)

    # 4. Data Augmentation
    x = data_augmentation(inputs)

    # 5. Normalize pixels from [0,255] to [-1,1]
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    # 6. Feature Extraction
    x = base_model(x, training=False)

    # 7. Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)

    # 8. Dropout
    x = layers.Dropout(0.3)(x)

    # 9. Dense Layer
    x = layers.Dense(
        256,
        activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)

    # 10. Output layer for 64 animal categories
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="animal_predictions"
    )(x)

    # 11. Create Model
    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="general_animal_classifier"
    )

    # 12. Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_general_model()
    model.summary()

    print("\nGeneral Animal Model Created Successfully!")
    print("Output Classes:", model.output_shape[-1])
