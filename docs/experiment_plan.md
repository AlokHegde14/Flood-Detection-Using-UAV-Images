# Experiment Plan – Flood Detection Using UAV Images

## Locked Design Decisions

1. **Data split**
   - Group-aware stratified 70/30.
   - Neighbouring frames (same `group` id) stay together.
   - 3 seeds: 42, 123, 456 (seed 42 already generated).

2. **Preprocessing**
   - Median blur (kernel 3 or 5).
   - Resize to 224×224.
   - Normalise to [0, 1].
   - Augmentation **only on training set**: horizontal/vertical flips, brightness jitter, random crop.

3. **Haar cascades**
   - Buildings and roads.
   - Trained with OpenCV 3.4 cascade training tools.
   - Positive windows cut **only from TRAIN masks**.
   - Crops inherit the label of the source image.

4. **Model runs (fixed epochs, same optimizer settings)**
   - **A**: Custom CNN (2 conv+pool blocks) on full images only.  
     Learning rate = 0.0001, class weights applied.
   - **B**: Same CNN + landmark crops from Haar detectors.
   - **C**: Same CNN + equal number of random crops (class-balanced).
   - **ResNet50**: ImageNet-pretrained transfer learning on the same splits.

5. **Evaluation (flooded class is the positive class)**
   - Precision, Recall, F1-score
   - ROC-AUC
   - Confusion matrix (TN, FP, FN, TP)
   - Accuracy reported but not primary.

6. **Cross-region test**
   - Models trained on FloodNet are evaluated unchanged on LADI v2 (`flooding_any` label).

## Code Organisation

- `src/data_utils.py` – loading CSVs, image reading, preprocessing, augmentation.
- `src/model.py` – CNN architecture and ResNet50 wrapper.
- `src/train.py` – training loop with class weights and seed control.
- `src/evaluate.py` – metric calculation and result saving.
- `src/haar_utils.py` – helpers for cascade training and crop extraction.

All modules are written so every team member can explain them.
