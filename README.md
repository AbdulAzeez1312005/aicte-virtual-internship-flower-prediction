# Flower Prediction CNN

TensorFlow CNN project that trains a flower classifier using TensorFlow's flower photos dataset and predicts a flower class from an image URL.

## Files

- `flower_cnn.py` - downloads the dataset, trains the CNN, displays accuracy/loss plots, and saves the model.
- `predict_flower.py` - loads `flower_classifier_scratch.keras` and predicts a flower from a test image URL.
- `flower_classifier_scratch.keras` - trained model.

## Setup

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install tensorflow matplotlib numpy
```

## Train

```powershell
python flower_cnn.py
```

The dataset is downloaded automatically to TensorFlow's local Keras cache; it is not stored in this repository.

## Predict

```powershell
python predict_flower.py
```
