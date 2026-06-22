# DeepDiagnosis

DeepDiagnosis is a medical multi-class classification system built around a soft-voting ensemble of XGBoost and a TensorFlow MLP. It predicts likely diseases from symptom inputs and serves the model through a Flask API and browser UI.

## Highlights

- 723 disease classes
- 373 symptom features
- XGBoost plus neural-network ensemble
- Flask API for prediction and health status
- CPU-friendly inference path

## Repository Layout

```text
DeepDiagnosis/
|-- app.py
|-- train.py
|-- requirements.txt
|-- templates/
`-- models/                # generated locally after training
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training

The dataset is intentionally excluded from the repository. By default, training expects it at:

```text
data/Final_Augmented_dataset_Diseases_and_Symptoms.csv
```

You can override both the dataset location and model output directory:

```powershell
$env:DEEPDIAGNOSIS_DATASET="D:\path\to\Final_Augmented_dataset_Diseases_and_Symptoms.csv"
$env:DEEPDIAGNOSIS_MODEL_DIR="D:\path\to\models"
python train.py
```

Training writes:

- `feature_names.json`
- `label_encoder.joblib`
- `scaler.joblib`
- `xgb_model.joblib`
- `nn_model.keras`
- `ensemble_config.json`
- `training_summary.json`

## Running The API

```bash
python app.py
```

Key endpoints:

- `GET /`
- `POST /predict`
- `GET /symptoms`
- `GET /diseases`
- `GET /health`

If model artifacts are missing, the app now stays up and reports a degraded health state instead of crashing at import time.

## Notes

- Inference is forced onto CPU for portability.
- Model artifacts and dataset files are not committed.
- This project is a research and decision-support system, not a clinical diagnostic substitute.
