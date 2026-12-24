# Automated Pavement Crack Classification (Improved ResNet-50 + MobileNetV2 Hybrid Ensemble)

Controlled Before-vs-After improvement on the ResNet-50 + MobileNetV2 soft-voting ensemble from Moyano-Ayala et al. (2026) evaluated on the **SDNET2018 Pavement** subset (24,334 patches; 8.33:1 class imbalance; 80/10/10 stratified split, `seed=42`).

## Key Results (Held-Out Test Set, N = 2,434; 261 Cracked)

| Pipeline & Operating Point | Thr | Acc | Prec | Recall | F1 | F2 | PR-AUC | ROC-AUC | FN | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Before:** Baseline Ensemble (`a=0.65`, default) | 0.50 | 0.9593 | 0.8971 | 0.7011 | 0.7871 | 0.7332 | 0.8699 | 0.9605 | 78 | 21 |
| **After:** Hybrid Ensemble (`w=0.85`, `opt-F1`) | 0.33 | **0.9610** | 0.8458 | **0.7778** | **0.8104** | 0.7905 | **0.8706** | **0.9614** | **58** | 37 |
| **After:** Hybrid Ensemble (`w=0.85`, `opt-F2`) | 0.09 | 0.9199 | 0.5846 | **0.8736** | 0.7005 | **0.7950** | **0.8706** | **0.9614** | **33** | 162 |

- **DIP Pre-processing:** Bilateral Filter (`d=5`) + CLAHE on CIELAB `L`-channel (+61.4% mean RMS contrast).
- **Training Intervention:** Random Shadow polygon augmentation (`p=0.4`) + Class-Weighted Focal Loss (`gamma=2.0`, `w+=2.887`).
- **Post-Processing:** Temperature Scaling (`T_base=0.9889`, `T_prop=0.2749`; DIP-Focal ECE reduced from `0.1921` to `0.0264`; Hybrid ECE `0.0095`, Brier `0.0314`) + Hybrid Late Fusion (`w=0.85`) + validation-tuned `opt-F1` / `opt-F2` thresholds.

## Repository Structure
- `pavement_crack_hybrid_experiment.ipynb` — Complete reproducible Google Colab notebook (Cells 1–8).
- `app.py` — Interactive Gradio web inspection prototype.
- `results/` — Evaluation tables (`.csv`) and calibrated deployment parameters (`deploy_config.json`).
- `figures/` — Training curves, PR/ROC/calibration plots, threshold sweep, and confusion matrices.
- `demo_samples/` — Held-out SDNET2018 test patches for quick app testing.

## Quick Start
```bash
pip install -r requirements.txt
# Download the 4 trained model checkpoints (.pth) into models/ from Google Drive:
https://drive.google.com/drive/folders/1kGUzu71W1hTlK99QvTSDPLK8fU8EUCSz?usp=sharing
python app.py
```
