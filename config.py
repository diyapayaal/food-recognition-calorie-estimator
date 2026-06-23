"""
Configuration file for Food Recognition and Calorie Estimation project.
Centralized hyperparameters and constants.
"""

# ==================== Dataset Configuration ====================
DATASET_ROOT = "dataset/food11"
TRAIN_DIR = f"{DATASET_ROOT}/train"
TEST_DIR = f"{DATASET_ROOT}/test"

# ==================== Model Configuration ====================
MODEL_NAME = "resnet18"
MODEL_PATH = "models/food_classifier.pth"
NUM_CLASSES = 11
INPUT_SIZE = 224

# ==================== Training Configuration ====================
NUM_EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_WORKERS = 4

# ==================== Device Configuration ====================
DEVICE = "cuda"  # Will be set to "cpu" if CUDA not available

# ==================== Food Classes ====================
FOOD_CLASSES = [
    "apple_pie",
    "cheesecake",
    "chicken_curry",
    "french_fries",
    "fried_rice",
    "hamburger",
    "hot_dog",
    "ice_cream",
    "omelette",
    "pizza",
    "sushi"
]

# ==================== Calorie Mapping ====================
CALORIE_MAP = {
    "apple_pie": 296,
    "cheesecake": 321,
    "chicken_curry": 243,
    "french_fries": 312,
    "fried_rice": 163,
    "hamburger": 295,
    "hot_dog": 290,
    "ice_cream": 207,
    "omelette": 154,
    "pizza": 266,
    "sushi": 130
}

# ==================== Data Augmentation Configuration ====================
AUGMENTATION_CONFIG = {
    "resize": (INPUT_SIZE, INPUT_SIZE),
    "horizontal_flip_prob": 0.5,
    "rotation_degrees": 10,
}
