# Deep-Learning Based Flood Detection From UAV Aerial Images Using Landmark Features

**Mini Project (24AM5PWMPW)**  
Department of Machine Learning  
B.M.S. College of Engineering, Bengaluru  
B.E. in Artificial Intelligence and Machine Learning – V Semester  
A.Y. 2026-2027  

**Guide:** Prof. Kavyashree, Assistant Professor, Dept. of MEL, BMSCE

**Review 2:** 28 December 2026 (with external examiners)

## Team Members

| Name | USN | Role |
|------|-----|------|
| Syed Abdul Mannan | 1BF24AI175 | Data pipeline, CNN, ResNet50, evaluation |
| Akash Mahantesh Pattanashetti | 1BM24AI008 | Haar cascades, landmark crops, cascade metrics |
| Alok Hegde | 1BM24AI012 | Demo, unit tests, screenshots, GitHub, documents |

## Project Overview

This project reproduces and extends the approach of Munawar et al. (2021) on public UAV aerial imagery. We detect flooded vs. non-flooded scenes using a combination of classical landmark detection (Haar cascades for buildings and roads) and deep learning classifiers. Landmark crops extracted from training masks are used to augment the training set. We compare a small custom CNN (images only vs. images + landmark crops vs. images + random crops) against ResNet50 transfer learning. Cross-region generalisation is tested on LADI v2.

**Base papers:**
- Munawar, H. S., Ullah, F., Qayyum, S., & Heravi, A. (2021). Application of Deep Learning on UAV Based Aerial Images for Flood Detection. *Smart Cities*, 4(4), 1220–1242.
- Ibrahim, N. S., Sharun, S. M., Osman, M. K., Mohamed, S. B., & Abdullah, S. H. Y. S. (2021). The application of UAV images in flood detection using image segmentation techniques. *Indonesian Journal of Electrical Engineering and Computer Science*, 23(2), 1219–1226.

## Dataset

- **Primary:** FloodNet Track 1 labelled train set (~398 images: 51 flooded, 347 non-flooded, with pixel masks). Images stored in Google Drive; training performed on Colab T4.
- **Cross-region test:** LADI v2 using the `flooding_any` label. Models are tested unchanged (no fine-tuning).

**Important:** FloodNet images are **not** included in this repository (copyright / size). Only metadata CSVs and experiment outputs are stored here. Paths in the CSVs point to the team’s Google Drive.

## Experiment Plan (Locked)

- **Split:** Group-aware stratified 70/30 (neighbouring frames kept together). 3 random seeds.
- **Preprocessing:** Median blur, resize, normalise. Augmentation (horizontal/vertical flips, brightness, random crop) applied to training set only.
- **Haar cascades:** Buildings and roads trained with OpenCV 3.4 tools. Positive samples cut exclusively from **TRAIN** masks.
- **Runs:**
  - **A:** Baseline CNN (2 conv+pool, lr=0.0001, class weights) on full images only.
  - **B:** Run A + landmark crops (crops inherit source image label).
  - **C:** Run A + equal number of random crops (class-balanced).
  - **ResNet50:** Transfer learning on the same splits.
- **Metrics (flooded class):** Precision, Recall, F1, ROC-AUC + confusion matrix. Accuracy is reported but not used as the primary metric.
- **Fixed epochs** across all runs for fair comparison.

## Current Status

- Planning complete.
- Group-aware stratified split generated for seed 42 (`data/train_seed42.csv`, `data/test_seed42.csv`).
- Preliminary Run A (seed 42) results available in `results/` (see metrics below).
- Haar cascade training, Runs B/C, ResNet50, and remaining seeds are in progress.
- Cross-region LADI v2 evaluation pending.

### Preliminary Run A – Seed 42 (Flooded Class)

| Metric | Value |
|--------|-------|
| Precision | 0.25 |
| Recall | 0.882 |
| F1 | 0.390 |
| ROC-AUC | 0.768 |
| Accuracy | 0.588 |
| Confusion Matrix (TN, FP, FN, TP) | 52, 45, 2, 15 |
| Train / Test size | 284 / 114 (17 flooded in test) |

*These are intermediate results. Final numbers will be averaged over 3 seeds.*

## Repository Structure

```
├── data/          # Split CSVs (no images)
├── demo/          # Demonstration scripts / notebooks
├── docs/          # Additional documentation
├── models/        # Saved model weights (not yet uploaded)
├── results/       # Metrics, histories, predictions
├── src/           # Source code (modular, explainable)
├── tests/         # Unit tests
└── README.md
```

## Tools & Technologies

- Python 3
- Google Colab (T4 GPU)
- TensorFlow / Keras
- OpenCV 3.4 (Haar cascade training tools)
- scikit-learn
- NumPy, Matplotlib, Pandas
- FloodNet + LADI v2

## Setup (Colab)

1. Mount Google Drive containing the FloodNet images.
2. Update the base path in the data-loading scripts.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the pipeline scripts in `src/` in order (data → haar → train → evaluate).

## Rules Followed

- No invented results or references.
- No claims of being “first ever”.
- All code must be explainable by every team member.

---

*Last updated: 27 December 2026*
