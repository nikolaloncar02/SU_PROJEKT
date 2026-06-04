# 🎵 Environmental Sound Classification using Deep Learning

A CNN-based system for classifying urban environmental sounds using the [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) dataset, with an interactive Streamlit web application for real-time inference.

## Overview

This project extracts Mel-spectrogram features from audio recordings and trains a Convolutional Neural Network (CNN) with residual blocks to classify sounds into 10 urban sound categories. An ablation study is included to analyze the impact of different feature types on model performance.

**Achieved results on the test set (fold 10):**
- Accuracy: **81.12%**
- F1 macro: **0.828**
- Best class: gun_shot (97%) | Worst class: engine_idling (59%)

## Sound Classes

| Class | Description |
|-------|-------------|
| air_conditioner | Air conditioner hum |
| car_horn | Car horn |
| children_playing | Children playing |
| dog_bark | Dog barking |
| drilling | Drilling |
| engine_idling | Engine idling |
| gun_shot | Gunshot |
| jackhammer | Jackhammer |
| siren | Emergency siren |
| street_music | Street music |

## Project Structure

SU_PROJEKT/
├── app.py               # Streamlit web application
├── best_model.pth       # Trained CNN model weights
├── model_config.json    # Model configuration and feature parameters
├── requirements.txt     # Python dependencies
└── SU_PROJEKT.ipynb     # Jupyter notebook (training, EDA, evaluation)




## Requirements

- Python 3.9+
- See `requirements.txt` for all dependencies

- streamlit>=1.32.0
torch>=2.0.0
librosa>=0.10.0
soundfile>=0.12.0
numpy>=1.24.0
matplotlib>=3.7.0

## Installation

```bash
# Clone or download the project
cd SU_PROJEKT

# Install dependencies
pip install -r requirements.txt
```

## Running the App

```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`.

> **Note:** `best_model.pth` and `model_config.json` must be in the same folder as `app.py`.

## How to Use

1. Upload an audio file (`.wav`, `.mp3`, `.flac`, or `.ogg`)
2. Click **Analiziraj zvuk**
3. The app displays:
   - Predicted class with confidence score
   - Probability distribution chart across all 10 classes
   - Mel-spectrogram of the uploaded recording
   - Waveform visualization

## Model Architecture

| Block | Layers | Output channels |
|-------|--------|-----------------|
| Block 1 | Conv×2 + BN + ReLU + MaxPool + Dropout(0.2) | 32 |
| Block 2 | Conv×2 + BN + ReLU + MaxPool + Dropout(0.25) | 64 |
| Block 3 | Conv + ResBlock + MaxPool + Dropout(0.3) | 128 |
| Block 4 | Conv + ResBlock + AdaptiveAvgPool | 256 |
| Classifier | Linear(4096→512→256→10) + BN + Dropout | 10 |

**Training details:**
- Optimizer: AdamW with CosineAnnealingLR
- Regularization: Dropout, BatchNorm, Weight decay
- Augmentation: SpecAugment (time/frequency masking + Gaussian noise)
- Early stopping: triggered at epoch 29 (of max 50)
- Train/Val/Test split: folds 1–8 / fold 9 / fold 10

## Feature Extraction

| Parameter | Value |
|-----------|-------|
| Sample rate | 22050 Hz |
| Duration | 4.0 s |
| Mel filters | 128 |
| FFT window | 2048 |
| Hop length | 512 |
| Max frequency | 8000 Hz |

## Training the Model

Open and run `SU_PROJEKT.ipynb` to reproduce the full pipeline including EDA, feature extraction, model training, evaluation, and ablation study.

Dataset: https://urbansounddataset.weebly.com/urbansound8k.html

## References

- Salamon, J., Jacoby, C., & Bello, J. P. (2014). A Dataset and Taxonomy for Urban Sound Research. *ACM MM 2014*.
- Librosa: https://librosa.org/doc/latest/index.html
- PyTorch: https://pytorch.org/docs/stable/index.html
