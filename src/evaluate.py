"""
Evaluation utilities for Flood Detection.
Reports flooded-class precision, recall, F1, ROC-AUC and confusion matrix.
"""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
)


def evaluate_model(model, X_test, y_test, run_name: str, seed: int, output_dir: str = "results"):
    """
    Evaluate a trained model and save metrics + predictions.
    Positive class = flooded (label 1).
    """
    probs = model.predict(X_test, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "run": run_name,
        "seed": seed,
        "flooded_precision": float(precision_score(y_test, preds, zero_division=0)),
        "flooded_recall": float(recall_score(y_test, preds, zero_division=0)),
        "flooded_f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y_test, preds).ravel().tolist(),
        "n_test": int(len(y_test)),
        "n_test_flooded": int(y_test.sum()),
    }

    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, f"{run_name}_seed{seed}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    pred_df = pd.DataFrame({
        "true_label": y_test,
        "prob_flooded": probs,
        "pred_label": preds,
    })
    pred_path = os.path.join(output_dir, f"{run_name}_seed{seed}_preds.csv")
    pred_df.to_csv(pred_path, index=False)

    print(f"Metrics saved to {metrics_path}")
    return metrics
