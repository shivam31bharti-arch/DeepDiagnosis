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

import json
import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("DEEPDIAGNOSIS_MODEL_DIR", BASE_DIR / "models"))
REQUIRED_ARTIFACTS = [
    "label_encoder.joblib",
    "scaler.joblib",
    "feature_names.json",
    "training_summary.json",
]

app_state = {
    "loaded": False,
    "error": None,
    "label_encoder": None,
    "scaler": None,
    "feature_names": [],
    "training_summary": {},
    "version": "unavailable",
    "xgb_model": None,
    "nn_model": None,
    "xgb_weight": 0.5,
    "nn_weight": 0.5,
}


def _artifact_path(name: str) -> Path:
    return MODEL_DIR / name


def _missing_artifacts() -> list[str]:
    return [name for name in REQUIRED_ARTIFACTS if not _artifact_path(name).exists()]


def ensure_models_loaded() -> bool:
    if app_state["loaded"]:
        return True

    missing = _missing_artifacts()
    if missing:
        app_state["error"] = (
            "Missing model artifacts: "
            + ", ".join(missing)
            + ". Train the models with `python train.py` first."
        )
        return False

    print("Loading model artifacts ...")
    started_at = time.time()

    try:
        label_encoder = joblib.load(_artifact_path("label_encoder.joblib"))
        scaler = joblib.load(_artifact_path("scaler.joblib"))

        with open(_artifact_path("feature_names.json"), encoding="utf-8") as handle:
            feature_names = json.load(handle)

        with open(_artifact_path("training_summary.json"), encoding="utf-8") as handle:
            training_summary = json.load(handle)

        version = training_summary.get("version", "V1")
        xgb_model = None
        nn_model = None
        xgb_weight = 0.5
        nn_weight = 0.5

        if version.startswith("V3"):
            xgb_model = joblib.load(_artifact_path("xgb_model.joblib"))
            nn_model = tf.keras.models.load_model(_artifact_path("nn_model.keras"))
            with open(_artifact_path("ensemble_config.json"), encoding="utf-8") as handle:
                ensemble_config = json.load(handle)
            xgb_weight = ensemble_config["xgb_weight"]
            nn_weight = ensemble_config["nn_weight"]
            print(f"  Ensemble mode: XGB({xgb_weight:.1f}) + NN({nn_weight:.1f})")
        else:
            nn_model = tf.keras.models.load_model(_artifact_path("model.keras"))
            print(f"  Single model mode: {nn_model.name}")

        app_state.update(
            {
                "loaded": True,
                "error": None,
                "label_encoder": label_encoder,
                "scaler": scaler,
                "feature_names": feature_names,
                "training_summary": training_summary,
                "version": version,
                "xgb_model": xgb_model,
                "nn_model": nn_model,
                "xgb_weight": xgb_weight,
                "nn_weight": nn_weight,
            }
        )

        print(f"Loaded in {time.time() - started_at:.2f}s")
        print(f"  Version : {version}")
        print(f"  Classes : {len(label_encoder.classes_)}")
        print(f"  Features: {len(feature_names)}")
        return True
    except Exception as exc:
        app_state["error"] = f"Failed to load model artifacts: {exc}"
        return False


app = Flask(__name__, template_folder="templates")


def symptoms_to_vector(symptom_list):
    feature_names = app_state["feature_names"]
    vector = np.zeros(len(feature_names), dtype=np.float32)
    symptom_set = {symptom.lower().strip() for symptom in symptom_list}
    for idx, feature in enumerate(feature_names):
        if feature.lower().strip() in symptom_set:
            vector[idx] = 1.0
    return vector


def predict_diseases(symptom_list, top_k=5):
    if not ensure_models_loaded():
        raise RuntimeError(app_state["error"])

    vector = symptoms_to_vector(symptom_list).reshape(1, -1)
    vector_scaled = app_state["scaler"].transform(vector).astype(np.float32)
    version = app_state["version"]

    if version.startswith("V3") and app_state["xgb_model"] is not None:
        xgb_proba = app_state["xgb_model"].predict_proba(vector)
        nn_proba = app_state["nn_model"].predict(vector_scaled, verbose=0)
        proba = app_state["xgb_weight"] * xgb_proba[0] + app_state["nn_weight"] * nn_proba[0]
    else:
        proba = app_state["nn_model"].predict(vector_scaled, verbose=0)[0]

    top_indices = np.argsort(proba)[::-1][:top_k]
    return [
        {
            "disease": app_state["label_encoder"].classes_[idx],
            "confidence": round(float(proba[idx]) * 100, 2),
        }
        for idx in top_indices
    ]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not ensure_models_loaded():
        return jsonify({"error": app_state["error"]}), 503

    data = request.get_json(force=True)
    if not data or "symptoms" not in data:
        return jsonify({"error": 'JSON body required: {"symptoms": [...]}'}), 400

    symptoms = data.get("symptoms", [])
    top_k = int(data.get("top_k", 5))

    if not isinstance(symptoms, list) or not symptoms:
        return jsonify({"error": "symptoms must be a non-empty list"}), 400

    feature_names = app_state["feature_names"]
    normalized_input = {symptom.lower().strip() for symptom in symptoms}
    matched = [feature for feature in feature_names if feature.lower().strip() in normalized_input]
    unmatched = [
        symptom for symptom in symptoms if symptom.lower().strip() not in normalized_input.intersection(
            {feature.lower().strip() for feature in feature_names}
        )
    ]

    predictions = predict_diseases(symptoms, top_k=top_k)

    return jsonify(
        {
            "status": "ok",
            "symptoms_received": len(symptoms),
            "symptoms_matched": len(matched),
            "unmatched_symptoms": unmatched,
            "predictions": predictions,
        }
    )


@app.route("/symptoms")
def get_symptoms():
    if not ensure_models_loaded():
        return jsonify({"error": app_state["error"]}), 503
    feature_names = app_state["feature_names"]
    return jsonify({"symptoms": sorted(feature_names), "count": len(feature_names)})


@app.route("/diseases")
def get_diseases():
    if not ensure_models_loaded():
        return jsonify({"error": app_state["error"]}), 503
    diseases = sorted(app_state["label_encoder"].classes_.tolist())
    return jsonify({"diseases": diseases, "count": len(diseases)})


@app.route("/health")
def health():
    loaded = ensure_models_loaded()
    training_summary = app_state["training_summary"]
    label_encoder = app_state["label_encoder"]
    feature_names = app_state["feature_names"]
    return jsonify(
        {
            "status": "ok" if loaded else "degraded",
            "version": app_state["version"],
            "model_loaded": loaded,
            "model_dir": str(MODEL_DIR),
            "error": app_state["error"],
            "num_diseases": len(label_encoder.classes_) if label_encoder is not None else 0,
            "num_symptoms": len(feature_names),
            "test_accuracy": training_summary.get("test_accuracy"),
            "top3_accuracy": training_summary.get("top3_accuracy"),
            "top5_accuracy": training_summary.get("top5_accuracy"),
            "ensemble": app_state["version"].startswith("V3"),
            "xgb_accuracy": training_summary.get("xgb_accuracy"),
            "nn_accuracy": training_summary.get("nn_accuracy"),
        }
    )


if __name__ == "__main__":
    ensure_models_loaded()
    print("\n" + "=" * 50)
    print("  DeepDiagnosis API - http://127.0.0.1:5000")
    print(f"  Version: {app_state['version']}")
    print("=" * 50 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
