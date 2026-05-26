# Industrial Surface Defect Detection (NEU-DET)

CNN-based quality control system for detecting surface defects on hot-rolled steel strips, using the NEU Surface Defect Database.

## Approach

Custom CNN architecture from scratch (no transfer learning) with two improvements:

1. **Skip connections** (ResNet-style) to prevent gradient degradation
2. **Squeeze-and-Excitation (SE) blocks** to recalibrate channel importance for texture-specific defect features

Architecture: 4 convolutional blocks `32 -> 64 -> 128 -> 256` with EarlyStopping and ReduceLROnPlateau.

## Dataset

**NEU-DET** (Northeastern University Surface Defect Database)
- 1,800 images across 6 defect classes
- 200x200 grayscale images of hot-rolled steel strips
- Pascal VOC XML annotations
- 70/15/15 stratified train/val/test split

## Results

- Classification report with per-class precision/recall/F1
- Confusion matrix visualization
- Grad-CAM interpretability maps

## Stack

Python, TensorFlow/Keras, scikit-learn, matplotlib, OpenCV

## Run

Originally developed on Kaggle. To run locally:

```bash
pip install tensorflow opencv-python scikit-learn matplotlib
jupyter notebook Controle_Qualite_Industriel_CNN_AMELIORE.ipynb
```
