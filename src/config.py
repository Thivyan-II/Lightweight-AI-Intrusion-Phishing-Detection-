import os
import random
import numpy as np
import tensorflow as tf

# Reproducibility
SEED = 42

# Dataset sampling and stratified split ratios
NETWORK_SAMPLE_SIZE = 20000
PHISHING_IMAGE_COUNT = 5000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Image input shape for MobileNetV2
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

# Deep learning hyperparameters (MobileNetV2 & CNN-LSTM)
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 5
DROPOUT_RATE = 0.4
L2_REG = 1e-4


def set_global_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
