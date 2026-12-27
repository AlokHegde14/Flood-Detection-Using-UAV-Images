"""
Helpers for Haar cascade training and landmark crop extraction.
Positives are cut only from TRAIN masks.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path


def extract_positive_windows(mask_path: str, min_size=(24, 24), max_windows=20):
    """
    Extract building/road positive windows from a binary mask.
    This is a simplified placeholder; the actual cascade training
    uses OpenCV 3.4 command-line tools (opencv_createsamples, opencv_traincascade).
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    # Simple contour-based extraction (replace with proper cascade positives)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    windows = []
    for cnt in contours[:max_windows]:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= min_size[0] and h >= min_size[1]:
            windows.append((x, y, w, h))
    return windows


def save_haar_crops(df: pd.DataFrame, cascade_xml: str, output_csv: str, crop_size=(64, 64)):
    """
    Run a trained cascade on images and save crop metadata.
    Crops inherit the source image label.
    """
    cascade = cv2.CascadeClassifier(cascade_xml)
    records = []

    for _, row in df.iterrows():
        img = cv2.imread(row["image_path"])
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dets = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=crop_size)
        for (x, y, w, h) in dets:
            records.append({
                "filename": row["filename"],
                "stem": row["stem"],
                "label": row["label"],
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
            })

    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} crops to {output_csv}")
    return out_df
