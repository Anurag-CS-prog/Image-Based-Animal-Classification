
from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split

from src.utils.config import (
    GENERAL_CLASS_NAMES,
    GENERAL_SOURCE_DIR,
    GENERAL_TRAIN_DIR,
    GENERAL_VALIDATION_DIR,
    GENERAL_TEST_DIR,
    RANDOM_SEED,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    if not GENERAL_SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Source dataset not found: {GENERAL_SOURCE_DIR}"
        )

    destination_dirs = [
        GENERAL_TRAIN_DIR,
        GENERAL_VALIDATION_DIR,
        GENERAL_TEST_DIR,
    ]

    # Avoid accidentally mixing old and new dataset files.
    for folder in destination_dirs:
        if folder.exists() and any(folder.rglob("*")):
            raise FileExistsError(
                f"{folder} already contains files. "
                "Please inspect it before running this script again."
            )

    total_train = 0
    total_validation = 0
    total_test = 0

    for class_name in GENERAL_CLASS_NAMES:
        source_folder = GENERAL_SOURCE_DIR / class_name

        if not source_folder.is_dir():
            raise FileNotFoundError(
                f"Missing animal category folder: {source_folder}"
            )

        images = sorted(
            file for file in source_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(images) < 3:
            raise ValueError(
                f"Not enough images in {class_name}: {len(images)}"
            )

        # 70% training and 30% temporary data.
        train_images, temporary_images = train_test_split(
            images,
            test_size=0.30,
            random_state=RANDOM_SEED,
        )

        # Divide remaining 30% equally into validation and testing.
        validation_images, test_images = train_test_split(
            temporary_images,
            test_size=0.50,
            random_state=RANDOM_SEED,
        )

        splits = [
            (GENERAL_TRAIN_DIR, train_images),
            (GENERAL_VALIDATION_DIR, validation_images),
            (GENERAL_TEST_DIR, test_images),
        ]

        for destination, selected_images in splits:
            class_destination = destination / class_name
            class_destination.mkdir(parents=True, exist_ok=True)

            for image_path in selected_images:
                shutil.copy2(
                    image_path,
                    class_destination / image_path.name,
                )

        total_train += len(train_images)
        total_validation += len(validation_images)
        total_test += len(test_images)

        print(
            f"{class_name}: "
            f"Train={len(train_images)}, "
            f"Validation={len(validation_images)}, "
            f"Test={len(test_images)}"
        )

    print("\n========== DATASET SPLIT COMPLETED ==========")
    print("Animal categories:", len(GENERAL_CLASS_NAMES))
    print("Training images:", total_train)
    print("Validation images:", total_validation)
    print("Testing images:", total_test)
    print("Total images:", total_train + total_validation + total_test)


if __name__ == "__main__":
    main()
