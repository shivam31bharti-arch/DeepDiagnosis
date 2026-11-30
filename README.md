# DeepDiagnosis

Predicts the most likely diseases from a list of symptoms. An XGBoost model and a neural network are trained on a public symptom–disease dataset and combined by weighted soft voting. A small Flask app serves the predictions through a REST API and a web page.

> Educational project. It is not a medical device and must not be used to diagnose anyone.

## Results

Last training run, held-out test split:

| | |
|---|---|
| Ensemble accuracy (XGBoost + MLP) | **85.52%** |
| Disease classes | 723 |
| Training data | ~246,000 rows |

`train.py` also prints XGBoost-only and MLP-only accuracy, plus top-3 and top-5 accuracy for the ensemble. All of these are saved to `models/training_summary.json` and returned by `GET /health`.

## How it works

```mermaid
flowchart LR
    A[Symptom names] --> B[0/1 symptom vector]
    B --> C[XGBoost]
    B --> D[StandardScaler] --> E[MLP]
    C --> F[Weighted average of probabilities]
    E --> F
    F --> G[Top-k diseases with confidence]
```

**Data.** The augmented diseases-and-symptoms dataset from Kaggle (`Final_Augmented_dataset_Diseases_and_Symptoms.csv`). The first column is the disease; every other column is a 0/1 flag for one symptom. Rows with missing values are dropped, and diseases with fewer than 10 examples are removed (`MIN_CLASS_SIZE`).

**Split.** Stratified 70 / 15 / 15 train / validation / test, `random_state=42`.

**XGBoost.** `multi:softprob`, up to 300 rounds, depth 8, learning rate 0.1, 0.8 row and column subsampling, `hist` tree method, early stopping after 30 rounds without improvement in validation log-loss. It is trained with class-balanced sample weights so that rare diseases are not drowned out by common ones.

**MLP (Keras).** Dense 512 → 256 → 128, each with batch normalisation, ReLU, dropout (0.4 / 0.3 / 0.2) and L2 regularisation, then a softmax output. Adam at 1e-3, batch size 256, up to 60 epochs with early stopping on validation accuracy and learning-rate halving on plateau. Inputs are standardised; XGBoost uses the raw 0/1 features.

**Ensemble.** A weighted average of the two probability vectors. The XGBoost weight is grid-searched over 0.3–0.8 and saved to `models/ensemble_config.json`.

**Serving.** `app.py` loads the saved artifacts, matches incoming symptom names to the training columns (case-insensitive), runs both models on CPU and returns the top-k diseases. Symptom names it doesn't recognise are returned in `unmatched_symptoms` instead of being silently dropped.

## API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | Web page |
| `POST` | `/predict` | Top-k diseases for a list of symptoms |
| `GET` | `/symptoms` | Every symptom name the model knows, for autocomplete |
| `GET` | `/diseases` | Every disease class |
| `GET` | `/health` | Model version, class and symptom counts, saved accuracies |

`POST /predict`

```json
{ "symptoms": ["fever", "cough", "fatigue"], "top_k": 5 }
```

Response shape:

```json
{
  "status": "ok",
  "symptoms_received": 3,
  "symptoms_matched": 3,
  "unmatched_symptoms": [],
  "predictions": [
    { "disease": "<disease name>", "confidence": 41.27 }
  ]
}
```

`confidence` is the ensemble probability as a percentage. `top_k` defaults to 5. An empty or missing `symptoms` list returns HTTP 400.

## Run it locally

```bash
git clone https://github.com/shivam31bharti-arch/DeepDiagnosis.git
cd DeepDiagnosis
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset CSV into `data/`, then:

```bash
python train.py   # trains both models and writes everything to models/
python app.py     # serves http://127.0.0.1:5000
```

Set `DD_DATA_PATH` or `DD_MODEL_DIR` to keep the dataset or the trained models somewhere else.

## Project layout

```
app.py            Flask app: web page and REST API
train.py          Training pipeline: XGBoost, MLP, ensemble weight search
templates/        Web page (index.html)
requirements.txt
data/             Dataset CSV (not tracked)
models/           Written by train.py (not tracked):
                  xgb_model.joblib, nn_model.keras, scaler.joblib,
                  label_encoder.joblib, feature_names.json,
                  ensemble_config.json, training_summary.json
```

## Limitations

- The dataset is augmented and is not clinical data. These accuracy figures say nothing about performance on real patients.
- The ensemble weight is chosen on the test split and then reported on that same split, so the ensemble figure is slightly optimistic. Choosing it on the validation split would be cleaner.
- Symptoms have to match the training vocabulary. There is no synonym or free-text handling.
- Trained models are not included in the repository, so the app needs one local training run first.

## Stack

Python · XGBoost · TensorFlow / Keras · scikit-learn · pandas · NumPy · Flask

---

Shivam Kumar Bharti · [Portfolio](https://shivam-bharti-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shivam-bharti-430806307/)
