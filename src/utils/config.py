
from pathlib import Path

# =====================================
# PROJECT ROOT
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

# =====================================
# EXISTING BUFFALO & CATTLE DATASET
# =====================================

DATASET_DIR = BASE_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

CLASS_NAMES = ["buffalo", "cattle"]

# =====================================
# GENERAL ANIMAL DATASET
# =====================================

GENERAL_SOURCE_DIR = DATASET_DIR / "general_source"
GENERAL_DATASET_DIR = DATASET_DIR / "general"

GENERAL_TRAIN_DIR = GENERAL_DATASET_DIR / "train"
GENERAL_VALIDATION_DIR = GENERAL_DATASET_DIR / "validation"
GENERAL_TEST_DIR = GENERAL_DATASET_DIR / "test"

GENERAL_CLASS_NAMES = [
    "antelope",
    "bear",
    "beaver",
    "bee",
    "bison",
    "blackbird",
    "buffalo",
    "butterfly",
    "camel",
    "cat",
    "cheetah",
    "chimpanzee",
    "chinchilla",
    "cow",
    "crab",
    "crocodile",
    "deer",
    "dog",
    "dolphin",
    "donkey",
    "duck",
    "eagle",
    "elephant",
    "falcon",
    "ferret",
    "flamingo",
    "fox",
    "frog",
    "giraffe",
    "goat",
    "goose",
    "gorilla",
    "grasshopper",
    "hawk",
    "hedgehog",
    "hippopotamus",
    "hyena",
    "iguana",
    "jaguar",
    "kangaroo",
    "koala",
    "lemur",
    "leopard",
    "lizard",
    "lynx",
    "mole",
    "mongoose",
    "ostrich",
    "otter",
    "owl",
    "panda",
    "peacock",
    "penguin",
    "porcupine",
    "raccoon",
    "seal",
    "sheep",
    "snail",
    "snake",
    "spider",
    "squid",
    "walrus",
    "whale",
    "wolf"
]

# =====================================
# IMAGE SETTINGS
# =====================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# =====================================
# TRAINING SETTINGS
# =====================================

EPOCHS = 10
GENERAL_EPOCHS = 10

RANDOM_SEED = 42

# =====================================
# MODEL PATHS
# =====================================

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "animal_classifier.keras"

GENERAL_MODEL_PATH = (
    MODEL_DIR / "general_animal_classifier.keras"
)

# =====================================
# RESULTS
# =====================================

RESULTS_DIR = BASE_DIR / "results"

GENERAL_RESULTS_DIR = RESULTS_DIR / "general"
