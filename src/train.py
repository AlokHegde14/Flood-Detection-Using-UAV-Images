"""
Training script skeleton for Flood Detection experiments.
Supports Runs A, B, C and ResNet50.
"""

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

from src.data_utils import load_split, preprocess_image, compute_class_weights
from src.model import build_baseline_cnn, build_resnet50


def train_run(
    run_name: str,
    train_csv: str,
    test_csv: str,
    seed: int = 42,
    epochs: int = 15,
    lr: float = 0.0001,
    batch_size: int = 16,
    use_resnet: bool = False,
    output_dir: str = "results",
):
    """
    Train one experimental run.
    Currently expects image paths in the CSV (Drive paths).
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)

    train_df = load_split(train_csv)
    test_df = load_split(test_csv)

    # Load images (slow if Drive is mounted; fine for Colab)
    X_train = np.array([preprocess_image(p) for p in train_df["image_path"]])
    y_train = train_df["label"].values.astype(np.float32)
    X_test = np.array([preprocess_image(p) for p in test_df["image_path"]])
    y_test = test_df["label"].values.astype(np.float32)

    class_weights = compute_class_weights(y_train)

    if use_resnet:
        model = build_resnet50()
    else:
        model = build_baseline_cnn()

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        verbose=1,
    )

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, f"{run_name}_seed{seed}.h5")
    model.save(model_path)

    # Save history
    hist_path = os.path.join(output_dir, f"{run_name}_seed{seed}_history.csv")
    pd.DataFrame(history.history).to_csv(hist_path, index=False)

    print(f"Run {run_name} (seed {seed}) finished. Model saved to {model_path}")
    return model, history


if __name__ == "__main__":
    # Example: Run A, seed 42
    train_run(
        run_name="runA",
        train_csv="data/train_seed42.csv",
        test_csv="data/test_seed42.csv",
        seed=42,
        epochs=15,
        lr=0.0001,
        use_resnet=False,
    )
