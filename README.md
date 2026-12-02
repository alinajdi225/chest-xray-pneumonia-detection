# 🫁 Pneumonia Detection from Chest X-Rays

A deep learning project that classifies pediatric chest X-ray images as **NORMAL** or **PNEUMONIA**. It compares a **CNN built from scratch** with **transfer learning (ResNet-50 pre-trained on ImageNet)**, and looks critically at what the models actually learn.

<p align="center">
  <img src="images/sample_images.png" width="85%" alt="Sample chest X-rays: normal, bacterial pneumonia, viral pneumonia">
</p>

## Results

Evaluated once on the 624-image held-out test set (decision threshold 0.5):

| Model | Accuracy | Precision | Recall (sensitivity) | Specificity | F1-score | ROC-AUC |
|---|---|---|---|---|---|---|
| CNN from scratch (4.4 M params) | 83.5% | 79.8% | 98.5% | 58.5% | 0.882 | 0.957 |
| **ResNet-50, transfer learning (23.5 M params)** | **94.2%** | **92.8%** | **98.5%** | **87.2%** | **0.955** | **0.986** |

<p align="center">
  <img src="images/confusion_matrices.png" width="80%" alt="Confusion matrices">
</p>

**Key takeaways**
- Both models detect **384 of 390 pneumonia cases**. Transfer learning makes the big difference on **healthy patients**: false alarms drop from 97 to 30.
- The pre-trained network needs about half as many epochs and trains far more stably than the CNN from scratch.
- Accuracy alone is misleading on this imbalanced data: a model that always answers "pneumonia" already scores 62.5%.
- Grad-CAM and a look at image statistics show that the models may partly rely on **acquisition shortcuts** (image size, aspect ratio, side markers). The notebook discusses this openly.

## Project steps

All the work is in [`chest_xray_pneumonia_detection.ipynb`](chest_xray_pneumonia_detection.ipynb), with explanations throughout.

1. **Data exploration**: class distribution, sample images, bacterial vs. viral cases, image sizes and aspect ratios, average X-ray per class.
2. **Preprocessing**
   - The official validation set has only 16 images, so I re-split the training data into 85% train / 15% validation, **grouped by patient** to avoid data leakage.
   - Images are converted to grayscale, resized to 224×224, and normalised with ImageNet statistics.
   - **Data augmentation** (random crop/zoom, ±10° rotation, shifts, brightness/contrast) is applied to the training data only. Horizontal flips are left out on purpose, because they would put the heart on the wrong side.
   - **Class imbalance** (~74% pneumonia) is handled with a `WeightedRandomSampler`, which gives balanced batches made of freshly augmented copies of the minority class.
3. **Models**
   - *CNN from scratch*: 4 convolutional blocks (Conv → BatchNorm → ReLU ×2 → MaxPool), then Dense(256) → Dropout → Dense(1).
   - *Transfer learning*: ResNet-50 with ImageNet weights, trained in two phases. First the backbone is frozen and only the new head trains. Then the whole network is fine-tuned with a small learning rate.
   - Training uses AdamW, ReduceLROnPlateau, early stopping on validation loss, and mixed precision on the GPU.
4. **Evaluation**: accuracy, precision, recall, specificity, F1, ROC-AUC, confusion matrices, ROC and precision-recall curves, and the effect of the decision threshold.
5. **Interpretation**: Grad-CAM heatmaps and analysis of the most confident mistakes.
6. **Conclusion**: limitations and the ethical and practical considerations of using AI in healthcare.

<p align="center">
  <img src="images/curves_resnet.png" width="85%" alt="ResNet-50 training curves">
</p>
<p align="center">
  <img src="images/gradcam.png" width="85%" alt="Grad-CAM heatmaps">
</p>

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle: 5,856 anterior-posterior chest X-rays of children aged 1 to 5 from Guangzhou Women and Children's Medical Center.
Original publication: Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 2018.

| Split | Normal | Pneumonia | Total |
|---|---|---|---|
| train (original) | 1,341 | 3,875 | 5,216 |
| val (original) | 8 | 8 | 16 |
| test | 234 | 390 | 624 |

The dataset is **not** included in this repository. The notebook downloads it automatically (about 1.2 GB) into `data/`.

## How to run

```bash
git clone https://github.com/alinajdi225/chest-xray-pneumonia-detection.git
cd chest-xray-pneumonia-detection
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

# Install PyTorch for your system first (GPU recommended): https://pytorch.org/get-started/locally/
# e.g. pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

jupyter notebook chest_xray_pneumonia_detection.ipynb
```

Then run all cells. On an NVIDIA RTX 3060 Laptop GPU, the whole notebook takes about 45 minutes (≈23 min for the CNN and ≈16 min for ResNet-50). It also runs on Google Colab or Kaggle notebooks. Results can vary slightly between runs because GPU computations are not fully deterministic.

Developed with Python 3.11, PyTorch 2.7.1, torchvision 0.22.1 and scikit-learn.

## Repository structure

```
├── chest_xray_pneumonia_detection.ipynb   # the full project, executed with outputs
├── images/                                # figures used in this README + test_metrics.csv
├── requirements.txt
├── data/                                  # (not tracked) dataset + image cache
└── models/                                # (not tracked) trained model weights
```

## Limitations & ethics

All data comes from one hospital and one age group, the labels are imperfect, and the model has not been externally validated or calibrated. It is meant as a decision-support demonstration, not a diagnostic tool. The notebook's final section covers these limitations, the possible shortcut learning, and the ethical issues of AI in healthcare (asymmetric error costs, bias, transparency, privacy).

> ⚠️ **Disclaimer:** this project is for educational and research purposes only. It is not a medical device and must not be used for clinical diagnosis.
