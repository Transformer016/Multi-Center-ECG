# Multi-Center-ECG: Cross-Center ECG Analysis with Transformer-Based Deep Learning

This repository contains the implementation code for multi-center electrocardiogram (ECG) analysis using Transformer-based deep learning models. The project focuses on detecting Structural Heart Disease (SHD) and Ventricular Arrhythmia (VA) across multiple medical centers.

## Overview

This research utilizes 12-lead ECG data from four publicly available databases to develop and evaluate deep learning models for cardiac disease detection. The project implements three training strategies:

- **Single-center training**: Models trained on individual center data
- **Pooled ERM (Empirical Risk Minimization)**: Combined training on all centers
- **DANN (Domain-Adversarial Neural Network)**: Domain adaptation for cross-center generalization

## Project Structure

The code is organized into 7 stages:

- **stage0**: Data preprocessing and quality control
- **stage1**: Label mapping and cohort definition
- **stage2**: Domain characterization and distribution analysis
- **stage3**: Baseline model development and training
- **stage4**: Main experiments and cross-center evaluation
- **stage5**: Calibration analysis and performance assessment
- **stage6**: Explainability analysis and attention visualization

## Datasets

This project uses four publicly available ECG datasets:

### 1. Chapman-Shaoxing Dataset
- **Download**: https://doi.org/10.13026/C2V94F
- **Description**: 12-lead ECG recordings from Chapman University and Shaoxing People's Hospital
- **Sample Size**: 1,631 records (after inclusion criteria)
- **Sampling Rate**: 500 Hz

### 2. Georgia 12-Lead ECG Challenge Dataset
- **Download**: https://doi.org/10.13026/v0xv-8y45
- **Description**: 12-lead ECG database from the PhysioNet/CinC Challenge 2020
- **Sample Size**: 2,434 records (after inclusion criteria)
- **Sampling Rate**: 500 Hz

### 3. PTB-XL Database
- **Download**: https://physionet.org/content/ptb-xl/
- **Description**: Large publicly available electrocardiography dataset
- **Sample Size**: 4,926 records (after inclusion criteria)
- **Sampling Rate**: 100 Hz (resampled to 250 Hz)

### 4. Zheng 12-Lead ECG Dataset
- **Download**: https://doi.org/10.6084/m9.figshare.c.5779802
- **Description**: Large-scale 12-lead ECG database from multiple centers in China
- **Sample Size**: 25,612 records (after inclusion criteria)
- **Sampling Rate**: 500 Hz

**Total Sample Size**: 34,603 ECG records across four centers

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- WFDB
- NeuroKit2

## Model Architecture

The model uses a Transformer-based architecture:
- **Input**: 12-lead ECG signals (2500 × 12, 10 seconds at 250 Hz)
- **Patch Embedding**: 50 time steps per patch, stride of 25
- **Transformer Encoder**: 6 layers, 8 attention heads, 256 dimensions
- **Classification Head**: Multi-label outputs for SHD (5 subtypes) and VA (3 subtypes)

## Tasks

### Task 1: Structural Heart Disease (SHD) Detection
Detects five subtypes:
- Myocardial Infarction (MI)
- Left Ventricular Hypertrophy (LVH)
- Bundle Branch Block (BBB)
- Conduction Disturbance (CD)
- ST-T Change (STTC)

### Task 2: Ventricular Arrhythmia (VA) Detection
Detects three subtypes:
- Ventricular Tachycardia (VT)
- Ventricular Fibrillation (VF)
- Premature Ventricular Contraction (PVC)

## Training

Each training strategy uses:
- **Optimizer**: AdamW (learning rate: 1e-4, weight decay: 1e-4)
- **Scheduler**: Cosine Annealing with 5-epoch warmup
- **Batch Size**: 128
- **Epochs**: 50 (with early stopping)
- **Loss Function**: Binary Cross-Entropy (BCE) for multi-label classification

## Evaluation Metrics

- **AUROC** (Area Under Receiver Operating Characteristic Curve)
- **AUPRC** (Area Under Precision-Recall Curve)
- **Brier Score** (calibration metric)
- **Expected Calibration Error (ECE)**
- **Decision Curve Analysis (DCA)**

## Usage

Each stage folder contains the corresponding code files. To run the pipeline:

1. Start with stage0 for data preprocessing
2. Progress through stages 1-6 sequentially
3. Each stage's code is self-contained in its respective `codes/` directory

## Citation

If you use this code or the methodologies described, please cite our work (citation information to be added upon publication).

## License

This project is intended for research purposes. Please refer to the individual dataset licenses for data usage terms.

## Contact

For questions or issues, please open an issue in this repository.

## Acknowledgments

We acknowledge the creators and contributors of the Chapman, Georgia, PTB-XL, and Zheng datasets for making their data publicly available for research.
