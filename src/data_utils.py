"""
Data utilities for Flood Detection project.
Handles CSV loading, image reading, preprocessing, and augmentation.
"""

import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def load_split(csv_path: str) -> pd.DataFrame:
    """Load a train or test split CSV."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Split file not found: {csv_path}")
    return pd.read_csv(csv_path)


def preprocess_image(image_path: str, target_size=(224, 224)) -> np.ndarray:
    """
    Read image, apply median blur, resize, and normalise to [0, 1].
    Returns float32 array of shape (H, W, 3).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.medianBlur(img, 5)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    return img


def get_augmentation_generator():
    """
    Training-only augmentation.
    Horizontal/vertical flips, brightness, and small random crops.
    """
    return ImageDataGenerator(
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=(0.8, 1.2),
        zoom_range=0.1,
        fill_mode="nearest",
    )


def compute_class_weights(labels: np.ndarray) -> dict:
    """
    Compute class weights for binary classification (0 = non-flooded, 1 = flooded).
    """
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return dict(zip(classes, weights))
