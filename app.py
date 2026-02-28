"""
DeepDiagnosis V3 - Flask API (Ensemble: XGBoost + Neural Net)
================================================================
Endpoints:
  GET  /            -> Premium web UI
  POST /predict     -> {"symptoms": [...]} -> top-K disease predictions
  GET  /symptoms    -> full symptom list (for autocomplete)
  GET  /diseases    -> full disease list
  GET  /health      -> API status
"""

import os
import sys
import json
import time
import numpy as np
import joblib

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # force CPU for inference
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from flask import Flask, request, jsonify, render_template

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# ──────────────────────────────────────────────
# LOAD ARTIFACTS
# ──────────────────────────────────────────────
print("Loading model artifacts ...")
_t = time.time()

label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
scaler        = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))

with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
    feature_names = json.load(f)

with open(os.path.join(MODEL_DIR, "training_summary.json")) as f:
    training_summary = json.load(f)

# Load models based on version
version = training_summary.get("version", "V1")
xgb_model = None
nn_model  = None
xgb_weight = 0.5
nn_weight  = 0.5

if version.startswith("V3"):
    # Ensemble mode
    xgb_model = joblib.load(os.path.join(MODEL_DIR, "xgb_model.joblib"))
    nn_model  = tf.keras.models.load_model(os.path.join(MODEL_DIR, "nn_model.keras"))
    ens_cfg   = json.load(open(os.path.join(MODEL_DIR, "ensemble_config.json")))
    xgb_weight = ens_cfg["xgb_weight"]
    nn_weight  = ens_cfg["nn_weight"]
    print(f"  Ensemble mode: XGB({xgb_weight:.1f}) + NN({nn_weight:.1f})")
else:
    nn_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "model.keras"))
    print(f"  Single model mode: {nn_model.name}")

print(f"Loaded in {time.time()-_t:.2f}s")
print(f"  Version : {version}")
print(f"  Classes : {len(label_encoder.classes_)}")
print(f"  Features: {len(feature_names)}")

# ──────────────────────────────────────────────
# FLASK APP
# ──────────────────────────────────────────────
app = Flask(__name__, template_folder="templates")


def symptoms_to_vector(symptom_list):
    vec = np.zeros(len(feature_names), dtype=np.float32)
    symptom_set = {s.lower().strip() for s in symptom_list}
    for i, feat in enumerate(feature_names):
        if feat.lower().strip() in symptom_set:
            vec[i] = 1.0
    return vec


def predict_diseases(symptom_list, top_k=5):
    vec = symptoms_to_vector(symptom_list).reshape(1, -1)
    vec_scaled = scaler.transform(vec).astype(np.float32)

    if version.startswith("V3") and xgb_model is not None:
        # Ensemble: XGBoost (raw features) + NN (scaled features)
        xgb_proba = xgb_model.predict_proba(vec)
        nn_proba  = nn_model.predict(vec_scaled, verbose=0)
        proba = xgb_weight * xgb_proba[0] + nn_weight * nn_proba[0]
    else:
        proba = nn_model.predict(vec_scaled, verbose=0)[0]

    top_k_idx = np.argsort(proba)[::-1][:top_k]
    results = []
    for idx in top_k_idx:
        results.append({
            "disease":    label_encoder.classes_[idx],
            "confidence": round(float(proba[idx]) * 100, 2)
        })
    return results


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    if not data or "symptoms" not in data:
        return jsonify({"error": "JSON body required: {\"symptoms\": [...]}"}), 400

    symptoms = data.get("symptoms", [])
    top_k    = int(data.get("top_k", 5))

    if not isinstance(symptoms, list) or len(symptoms) == 0:
        return jsonify({"error": "symptoms must be a non-empty list"}), 400

    matched   = [f for f in feature_names
                 if f.lower().strip() in {s.lower().strip() for s in symptoms}]
    unmatched = [s for s in symptoms
                 if s.lower().strip() not in {f.lower().strip() for f in feature_names}]

    predictions = predict_diseases(symptoms, top_k=top_k)

    return jsonify({
        "status":      "ok",
        "symptoms_received": len(symptoms),
        "symptoms_matched":  len(matched),
        "unmatched_symptoms": unmatched,
        "predictions": predictions
    })


@app.route("/symptoms")
def get_symptoms():
    return jsonify({"symptoms": sorted(feature_names), "count": len(feature_names)})


@app.route("/diseases")
def get_diseases():
    diseases = sorted(label_encoder.classes_.tolist())
    return jsonify({"diseases": diseases, "count": len(diseases)})


@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "version":      version,
        "model_loaded": True,
        "num_diseases": len(label_encoder.classes_),
        "num_symptoms": len(feature_names),
        "test_accuracy": training_summary.get("test_accuracy"),
        "top3_accuracy": training_summary.get("top3_accuracy"),
        "top5_accuracy": training_summary.get("top5_accuracy"),
        "ensemble":     version.startswith("V3"),
        "xgb_accuracy": training_summary.get("xgb_accuracy"),
        "nn_accuracy":  training_summary.get("nn_accuracy"),
    })


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  DeepDiagnosis API - http://127.0.0.1:5000")
    print(f"  Version: {version}")
    print("=" * 50 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
