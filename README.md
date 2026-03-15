# Domain Adaptation in Image Classification

A comparative study of adversarial, statistical, prediction-level, and generative domain adaptation methods for image classification.

## Table of Contents
* [Overview](#overview)
* [Requirements & Installation](#requirements--installation)
* [Datasets](#datasets)
* [Implemented Methods](#implemented-methods)
* [Experimental Protocol](#experimental-protocol)
* [Results](#results)
* [Contributors](#contributors)

## Overview
This repository implements four distinct domain adaptation paradigms to mitigate performance degradation caused by domain shift. The models are evaluated on two datasets exhibiting different covariate shifts: Office-Home (stylistic shift) and Camelyon17 (medical imaging/equipment shift). All classification models utilize a ResNet-50 backbone pretrained on ImageNet and are implemented in PyTorch.

## Requirements & Installation
To run this project, you will need a Python environment with PyTorch installed. GPU acceleration is highly recommended.

    # Clone the repository
    git clone https://github.com/yourusername/domain-adaptation-study.git
    cd domain-adaptation-study

    # Install dependencies
    pip install -r requirements.txt

## Datasets
The experiments are conducted on two datasets, utilizing a strict disjoint split evaluation protocol saved to JSON files to ensure reproducibility (Seed = 42):

1. **Office-Home (Art -> Clipart):** 65 object categories representing a severe stylistic shift. 
   * Split: 70% adaptation (3,055 images) / 30% test (1,310 images).
2. **Camelyon17 (Hospitals 0,1,2 -> Hospital 4):** Tumor detection in lymph nodes representing equipment and staining protocol shifts. 
   * Split: 60% adaptation (51,032 images) / 40% test (34,022 images).

## Implemented Methods

### 1. Baseline: Empirical Risk Minimization (ERM)
* Trains strictly on labeled source data using standard cross-entropy loss.

### 2. Domain-Adversarial Neural Network (DANN)
* Utilizes a Gradient Reversal Layer (GRL) during backpropagation to learn domain-invariant features.
* **Objective:** Minimizes classification loss while maximizing domain confusion through adversarial training.
* **Hyperparameters:** The GRL coefficient λ is dynamically scaled using a schedule that increases from 0 to 1 during training.

### 3. Deep CORAL + MMD (Statistical Alignment)
* Minimizes statistical discrepancy by aligning first-order (Maximum Mean Discrepancy) and second-order (Deep CORAL covariance) statistics between source and target domain features.
* **Objective:** The total loss is a weighted sum of classification, MMD, and CORAL losses.
* **Training Constraint:** Employs a λ warmup schedule (0.1 to 0.5 over 5 epochs) to stabilize early training.

### 4. Minimum Class Confusion (MCC)
* Operates at the prediction level by minimizing class confusion in target domain predictions, reducing uncertainty without adversarial networks.
* **Mechanism:** Applies temperature-scaled softmax (T=2.5) to compute a batch-wise class correlation matrix.

### 5. CycleGAN (Generative Translation)
* Translates source images to the target distribution directly in the pixel space using cycle consistency loss.
* **Note on Bottleneck:** The generative pipeline operates at 128x128 due to memory constraints, whereas the downstream ResNet-50 requires 224x224 inputs.

## Experimental Protocol
* **Optimizer:** SGD with momentum = 0.9 and weight decay = 10^-4.
* **Learning Rate:** 0.001.
* **Batch Size:** 32 with 224x224 inputs.
* **Epochs:** 15 for Office-Home, 5 for Camelyon17.
* **Data Augmentation:** Random horizontal flip, color jitter.

## Results

| Method | Office-Home (Art -> Clipart) | Camelyon17 (H0,1,2 -> H4) |
| :--- | :--- | :--- |
| **Baseline (ERM)** | 48.4% | 74.2% |
| **DANN** | 48.8% | 96.6% |
| **CORAL+MMD** | 48.9% | - |
| **MCC** | 48.7% | 96.1% |
| **CycleGAN** | 34.7% | - |

**Key Takeaways:**
* Feature-level (DANN) and prediction-level (MCC) methods successfully mitigated the hospital-to-hospital shift on Camelyon17, both exceeding 96% accuracy.
* CycleGAN caused severe negative transfer on Office-Home (-13.7% from baseline) due to resolution mismatch and translation artifacts.
* Analysis indicates that pixel-level translation is sensitive to the resolution pipeline (128x128 to 224x224).

## Contributors
* **Yağmur Balkır**
* **Bora Yıldız**
* **Can Badem**
* **Candan Tuna Mesut**
* **Mehmet Emir Karaaslan**
