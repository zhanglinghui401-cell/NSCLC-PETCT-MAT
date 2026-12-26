# Deep Learning-Derived ¹⁸F-FDG PET/CT Features of Tumors and Mediastinal Adipose Tissue for Preoperative T Stage Prediction in Non-Small Cell Lung Cancer

## Overview

This repository provides a reference implementation for binary pathological T-stage classification (pT1–T2 vs. pT3–T4) using tumor and mediastinal adipose tissue (MAT) PET/CT images and clinical–metabolic variables (CEA, SUVmax and MTV).
Four model configurations are included: tumor-only, tumor-plus-MAT, tumor-plus-clinical and full multimodal.

This repository provides a reference implementation of the core deep learning framework and does not include patient data or trained model weights. Exact reproduction of the original experiments requires the corresponding data and experiment configurations.

## Repository Structure

| File | Description |
| --- | --- |
| `models.py` | Defines the 3D imaging encoders, clinical MLP, fusion modules and classification models. |
| `data.py` | Handles patient-level data loading, image preprocessing, normalization and augmentation. |
| `run.py` | Implements backbone comparison, stratified five-fold training, checkpoint selection and independent evaluation. |
| `check.py` | Checks model architectures, input/output shapes and fusion behavior. |
| `smoke.py` | Tests the training and evaluation workflow using synthetic data. |
| `requirements.txt` | Lists the software dependencies. |
| `README.md` | Provides repository information and usage instructions. |

## Installation and Checks

Use Python 3.10.16 and PyTorch 2.6.0 with a suitable CPU or CUDA build.

```sh
python -m pip install -r requirements.txt
python check.py
python smoke.py
```

## Data Format

Prepare separate CSV manifests for training, internal testing and external testing, with consistent pseudonymous patient IDs. The full-model CSV header is:

```csv
id,label,CEA,SUVmax,MTV,tumor_ct,tumor_pet,tumor_mask,mat_ct,mat_pet,mat_mask
```

Use labels 0 (pT1–T2) and 1 (pT3–T4), with registered 3D PET/CT volumes and binary ROI masks. Image paths are relative to the CSV file.

## Usage

```sh
python run.py cv private/train.csv runs/tumor_r50 --mode ct --roi tumor --encoder r50
python run.py fit private/train.csv runs/full_fit --mode full --fold-reference runs/tumor_r50/folds.json
python run.py test private/internal.csv runs/full_internal --checkpoint runs/full_fit/best.pt
python run.py test private/external.csv runs/full_external --checkpoint runs/full_fit/best.pt
```

Training reuses the same stratified five-fold assignments as backbone comparison and selects the single checkpoint with the highest validation AUC across the five folds. Test cohorts are evaluated separately without further training. Run `python run.py --help` for available options.
