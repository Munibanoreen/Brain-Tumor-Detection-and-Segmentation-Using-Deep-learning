# Brain-Tumor-Detection-and-Segmentation-Using-Deep-learning

# AE-KDLight: Attention-Enhanced Knowledge Distillation with CBAM and RoPE for Brain Tumor Classification

## Overview

This repository contains the implementation of **AE-KDLight**, an attention-enhanced knowledge distillation framework for multi-class brain tumor classification using MRI images.

The proposed framework combines a high-capacity teacher network with a lightweight student network to achieve an effective balance between classification performance and computational efficiency.

The framework is designed to classify brain MRI images into four categories:

- Glioma Tumor
- Meningioma Tumor
- Pituitary Tumor
- No Tumor

## Proposed Framework

AE-KDLight follows a teacher–student knowledge distillation strategy.

### Teacher Network

The teacher network uses a **RegNetY-8GF** backbone enhanced with:

- Squeeze-and-Excitation (SE) blocks
- Efficient Channel Attention (ECA)
- Rotary Positional Encoding (RoPE)

These components support hierarchical feature extraction and global contextual representation.

### Student Network

The lightweight student network incorporates:

- Convolutional Block Attention Module (CBAM)
- Lightweight RoPE-based attention

The student is trained to learn discriminative representations from the teacher while maintaining lower computational complexity.

### Knowledge Distillation

The framework employs a multi-level knowledge distillation strategy using three loss components:

1. Cross-Entropy Loss
2. Kullback–Leibler Divergence-Based Distillation Loss
3. Feature Alignment Loss

The combined objective transfers predictive knowledge and intermediate feature representations from the teacher to the student.

## Datasets

The framework was evaluated using two brain MRI datasets containing four diagnostic classes.

**1. Benchmark Brain Tumor MRI Dataset**

- Total images: 5,600
- Training images: 3,920
- Testing images: 1,680
- Four classes with 1,400 images each.

**2. EPIC and CSCR Hospital Brain MRI Dataset**

- Total images: 12,064
- Training images: 9,650
- Testing images: 2,414
- Four diagnostic classes.

The original dataset partitions were maintained for independent evaluation.

**Note:** Please refer to the original dataset sources for access and usage conditions. MRI datasets are not redistributed through this repository.

## Repository Structure

The repository contains the implementation files, model definitions, training scripts, evaluation scripts, and configuration files.

Update this section to reflect the actual files and folders uploaded to GitHub.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/AE-KDLight-Brain-Tumor-Classification.git
cd AE-KDLight-Brain-Tumor-Classification
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The implementation includes the components required for training and evaluating the proposed AE-KDLight framework.

Before running the experiments:

1. Download the datasets from their original sources.
2. Organize the images according to their respective class directories.
3. Update the dataset paths in the configuration files.
4. Install the required dependencies.

Training and evaluation commands will be provided here after the corresponding scripts are finalized and uploaded.

## Experimental Evaluation

The proposed framework is evaluated for:

- Multi-class brain tumor classification.
- Teacher–student knowledge distillation.
- Attention mechanism effectiveness.
- Feature alignment.
- Classification performance.
- Model parameter reduction and inference efficiency.

The manuscript reports comparative and ablation experiments to investigate the contributions of the proposed components.

## Reproducibility

To support reproducibility, the repository will provide the implementation details required to reproduce the experiments, including:

- Model architecture and configuration.
- Training and evaluation scripts.
- Loss function implementation.
- Dataset partitioning information.
- Hyperparameter settings.
- Evaluation procedures.

Exact software versions, random seeds, and execution commands should be added according to the final experimental implementation.


Publication details and DOI will be added after publication.


## Contact

For questions regarding this implementation or research collaboration, please contact: munibanoreen809@gmail.com

**Muniba Noreen**  
Department of Computer Science  
UET TAXILA, Punjab, Pakistan.
University of Engineering and Technology, Taxila, Pakistan.

