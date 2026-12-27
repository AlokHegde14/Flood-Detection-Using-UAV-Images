"""
Unit tests for dataset integrity.
Run with: python -m pytest tests/  or simply python tests/test_dataset.py
"""

import os
import pandas as pd

# Update this path to your local/Drive location of the CSVs
BASE_PATH = "data"


def test_no_filename_overlap():
    train = pd.read_csv(os.path.join(BASE_PATH, "train_seed42.csv"))
    test = pd.read_csv(os.path.join(BASE_PATH, "test_seed42.csv"))
    overlap = set(train["filename"]) & set(test["filename"])
    assert len(overlap) == 0, f"Filename overlap found: {overlap}"
    print("TEST PASSED: No filename overlap")


def test_no_group_overlap():
    train = pd.read_csv(os.path.join(BASE_PATH, "train_seed42.csv"))
    test = pd.read_csv(os.path.join(BASE_PATH, "test_seed42.csv"))
    overlap = set(train["group"]) & set(test["group"])
    assert len(overlap) == 0, f"Group overlap found: {overlap}"
    print("TEST PASSED: No group overlap")


if __name__ == "__main__":
    test_no_filename_overlap()
    test_no_group_overlap()
    print("All tests passed.")
