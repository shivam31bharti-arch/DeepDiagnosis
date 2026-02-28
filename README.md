# DeepDiagnosis — Medical AI Classification System

A production-ready **XGBoost + Neural Network ensemble** for multi-class disease prediction across **723 conditions**.

> Built as part of research work published at IEEE conferences (2024).

---
## Live Demo

(Coming soon — working UI demo GIF will be added here)

---

## Overview

| Attribute | Value |
|---|---|
| **Dataset** | 246,000 rows × 373 symptom features |
| **Classes** | 723 disease categories |
| **Best accuracy** | 85.52% (Recall-optimized ensemble) |
| **Architecture** | Soft-voting ensemble: XGBoost + MLP |
| **Deployment** | Flask REST API |

**Design priority:** Recall-first (minimizing false negatives is critical in clinical classification — missing a disease is worse than a false alarm).

---

## Architecture

```
Input Symptoms (binary vector, 373 features)
            │
    ┌───────┴───────┐
    │               │
XGBoost (raw)    MLP Neural Net (scaled)
    │               │
    └───────┬───────┘
     Weighted soft-vote
            │
     Top-K Predictions
```

**Ensemble selection:** Weighted soft-voting with grid-searched weights. Outperforms both single models on this sparse binary tabular data.

---

## Project Structure

```
DeepDiagnosis/
├── train.py              # Ensemble training pipeline (XGBoost + MLP)
├── app.py                # Flask REST API
├── requirements.txt      # Dependencies
├── templates/            # Web UI
└── models/               # Serialized model artifacts (gitignored)
    ├── xgb_model.joblib
    ├── nn_model.keras
    ├── label_encoder.joblib
    ├── scaler.joblib
    ├── ensemble_config.json
    └── training_summary.json
```

---

## API Endpoints

### `POST /predict`
Predict top-K diseases from a list of symptoms.

**Request:**
```json
{
  "symptoms": ["fever", "cough", "fatigue"],
  "top_k": 5
}
```

**Response:**
```json
{
  "status": "ok",
  "symptoms_matched": 3,
  "predictions": [
    {"disease": "Influenza", "confidence": 72.4},
    {"disease": "Common Cold", "confidence": 14.1}
  ]
}
```

### `GET /symptoms`
Returns all 373 valid symptom names (for autocomplete).

### `GET /diseases`
Returns all 723 disease categories.

### `GET /health`
Returns model status, version, accuracy metrics.

---

## Training Pipeline

```bash
pip install -r requirements.txt
python train.py
```

Training stages:
1. Load & clean 246K-row dataset
2. Label encoding + stratified train/val/test split (70/15/15)
3. Train XGBoost (300 rounds, early stopping)
4. Train MLP Neural Net (60 epochs, early stopping + LR decay)
5. Grid search ensemble weights (XGB vs NN ratio)
6. Save all artifacts + training summary JSON

---

## Running the API

```bash
python app.py
# → http://127.0.0.1:5000
```

---

## Model Performance

| Model | Accuracy | Top-3 Accuracy |
|---|---|---|
| XGBoost | ~85%+ | — |
| Neural Net (MLP) | ~85% | — |
| **Ensemble** | **85.52%** | Higher |

> Note: On sparse binary tabular data with 700+ classes, XGBoost-based ensembles outperform pure neural network approaches (documented in literature).

---

## Research Context

This project is connected to IEEE-published research on ML-based medical classification:

- *"Beyond the Biopsy: A Comprehensive ML Approach to Thyroid Cancer Staging"* — ICoICI 2024 (**11 citations**)
- *"Risk Prediction of Heroin Drug Consumption using Machine Learning Algorithms"* — GCCIT 2024
- *"Predictive Modeling of Life Expectancy Using Machine Learning Algorithms"* — GCCIT 2024

**Author IEEE profile:** https://ieeexplore.ieee.org/author/37089739417

---

## Tech Stack

- **ML:** XGBoost, TensorFlow/Keras, Scikit-learn
- **API:** Flask
- **Data:** Pandas, NumPy
- **Serialization:** Joblib

---

## Notes

- Dataset file (`Final_Augmented_dataset_Diseases_and_Symptoms.csv`) and trained model artifacts are excluded from this repo due to size.
- The model runs on CPU for inference (CUDA disabled at startup for portability).
