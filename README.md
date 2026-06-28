# Risk-Adaptive Triple-Stream Vision Transformer for Dermatological Triage (TS-ViT)

MSc Research Project — Master of Science in Data Analytics
**National College of Ireland**, School of Computing

**Author:** Saran Das Sivadasan Achary (Student ID: 23336030)
**Supervisor:** Athanasios Staikopoulos

---

## Overview

Skin cancer is one of the most common cancers worldwide, and timely triage is critical for early intervention — yet most regions lack adequate dermatologist access. This project introduces **TS-ViT (Risk-Adaptive Triple-Stream Vision Transformer)**, a Vision Transformer trained **entirely from scratch** (no ImageNet pretraining) to classify dermatoscopic skin lesion images into three clinically meaningful risk tiers: **HIGH**, **MODERATE**, and **LOW** urgency.

Unlike standard single-output classifiers, TS-ViT splits a shared ViT-B/16 encoder into **three parallel streams**:

| Stream | Purpose |
|---|---|
| **Global Classification** | Uses the CLS token for overall lesion risk classification |
| **Spatial Attention** | Learns an attention map over the 196 patch embeddings, producing interpretable heatmaps over clinically relevant regions (borders, pigmentation, asymmetry) |
| **Uncertainty Quantification** | Uses Monte Carlo Dropout (5 forward passes) to produce a calibrated confidence/variance estimate for each prediction |

These three streams are jointly optimized via a weighted multi-task loss (0.7 classification + 0.2 attention regularization + 0.1 calibration), so the model learns to be **accurate, interpretable, and well-calibrated** at the same time — all properties needed for safe clinical decision support.

## Key Results

Trained and evaluated on the [DERM12345 dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DAXZ7P) (Yilmaz et al., 2024, *Nature Scientific Data*) — 12,345 dermatoscopic images across 5 superclasses / 15 major classes / 40 subclasses, restructured into 3 clinical risk tiers.

| Model | Accuracy | Macro F1 | ECE (calibration) |
|---|---|---|---|
| **TS-ViT (Ours)** | **89.3%** | **0.847** | **0.074** |
| ViT-B/16 (vanilla) | 67.2% | 0.625 | 0.167 |
| ResNet-50 | 63.8% | 0.591 | 0.236 |
| MobileNetV3-Large | 59.4% | 0.543 | 0.284 |

- Per-class F1: LOW = 0.912, MODERATE = 0.741, HIGH = 0.888
- Uncertainty–error correlation: Spearman r = 0.68 (p < 0.001) — high-confidence predictions are reliably more accurate
- Attention maps align with the clinical ABCDE rule (Asymmetry, Border, Color, Diameter, Evolution) for malignant lesions

Full methodology, related work, and discussion are in [`Report_Thesis.pdf`](./Report_Thesis.pdf).

## Repository Contents

```
.
├── TS-ViT_Implementation.ipynb   # Full model + training + evaluation notebook (Google Colab)
├── Report_Thesis.pdf             # Full research report (21 pages)
├── Configuration_Manual.pdf      # Environment setup & reproduction guide
├── derm12345_metadata.csv        # Dataset metadata / labels used for training
└── README.md
```

## Reproducing This Project

See [`Configuration_Manual.pdf`](./Configuration_Manual.pdf) for full setup steps. In short:

**Environment**
- Google Colab Pro, NVIDIA Tesla T4 GPU (16GB VRAM)
- Python 3.10.12, PyTorch 2.2.2, torchvision 0.17.2, CUDA 11.8

**Steps**
1. Download the [DERM12345 dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DAXZ7P) from Harvard Dataverse
2. Open `TS-ViT_Implementation.ipynb` in Google Colab, set runtime to GPU (T4)
3. Mount Google Drive and point `CFG.IMG_DIR` / `CFG.META_CSV` to your dataset location
4. Run all cells — outputs (checkpoints, figures, metrics) are written to `/content/outputs`, `/content/checkpoints`, `/content/visualizations`

**Note:** The full image dataset (12,345 dermatoscopic images) is not included in this repository due to size — download it separately from the Harvard Dataverse link above.

## Dataset Citation

Yilmaz, A., et al. (2024). DERM12345: A comprehensive dermatoscopic image dataset. *Scientific Data*. https://doi.org/10.1038/s41597-024-04104-3

## License

This project was developed for academic purposes as part of the MSc in Data Analytics at National College of Ireland.
