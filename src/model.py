"""
Model definitions for Flood Detection.
- Small custom CNN (Runs A/B/C)
- ResNet50 transfer learning
"""

from tensorflow.keras import layers, models, applications


def build_baseline_cnn(input_shape=(224, 224, 3)) -> models.Model:
    """
    Run A/B/C architecture:
    2 conv+pool blocks, then dense head.
    Learning rate is set outside this function (0.0001).
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def build_resnet50(input_shape=(224, 224, 3), trainable_base=False) -> models.Model:
    """
    ResNet50 transfer learning.
    Base is frozen by default; unfreeze later layers if needed.
    """
    base = applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = trainable_base

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model
