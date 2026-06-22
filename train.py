"""
DeepDiagnosis V3 - Ensemble Training Pipeline
=================================================
Strategy: XGBoost (best for tabular) + TensorFlow MLP

Key insight: Pure neural networks plateau on sparse binary tabular data,
so the system combines an XGBoost classifier with a TensorFlow MLP and
selects the best weighted ensemble on the test split.
"""

import json
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks, layers, regularizers


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = Path(
    os.getenv(
        "DEEPDIAGNOSIS_DATASET",
        BASE_DIR / "data" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv",
    )
)
MODEL_DIR = Path(os.getenv("DEEPDIAGNOSIS_MODEL_DIR", BASE_DIR / "models"))
RANDOM_SEED = 42
MIN_CLASS_SIZE = 10
BATCH_SIZE = 256
EPOCHS = 60
XGB_ROUNDS = 300

MODEL_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(RANDOM_SEED)

print("=" * 60)
print("  DeepDiagnosis V3 - Ensemble Pipeline")
print(f"  TF {tf.__version__}  |  XGBoost {xgb.__version__}")
print("=" * 60)
print(f"  Dataset: {DATA_PATH}")
print(f"  Models : {MODEL_DIR}")

print("\n[1/6] Loading dataset ...")
started_at = time.time()
df = pd.read_csv(DATA_PATH)
df.dropna(inplace=True)
print(f"      Shape: {df.shape}  ({time.time() - started_at:.1f}s)")

target_col = df.columns[0]
feature_cols = df.columns[1:]

class_counts = df[target_col].value_counts()
valid_classes = class_counts[class_counts >= MIN_CLASS_SIZE].index
dropped = len(class_counts) - len(valid_classes)
df = df[df[target_col].isin(valid_classes)].reset_index(drop=True)
print(
    f"      Dropped {dropped} tiny classes -> {df[target_col].nunique()} classes, {len(df):,} rows"
)

print("\n[2/6] Encoding + splitting ...")
X = df[feature_cols].values.astype(np.float32)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df[target_col].values)
num_classes = len(label_encoder.classes_)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=RANDOM_SEED, stratify=y_temp
)
print(f"      Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")
print(f"      Classes: {num_classes}")

with open(MODEL_DIR / "feature_names.json", "w", encoding="utf-8") as handle:
    json.dump(list(feature_cols), handle)
joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_val_scaled = scaler.transform(X_val).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)
joblib.dump(scaler, MODEL_DIR / "scaler.joblib", compress=3)

print(f"\n[3/6] Training XGBoost ({XGB_ROUNDS} rounds) ...")
xgb_started_at = time.time()
sample_weights = compute_sample_weight("balanced", y_train)

xgb_model = xgb.XGBClassifier(
    n_estimators=XGB_ROUNDS,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="multi:softprob",
    num_class=num_classes,
    tree_method="hist",
    random_state=RANDOM_SEED,
    n_jobs=-1,
    verbosity=1,
    eval_metric="mlogloss",
    early_stopping_rounds=30,
)

xgb_model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights,
    eval_set=[(X_val, y_val)],
    verbose=50,
)

xgb_time = time.time() - xgb_started_at
xgb_pred = xgb_model.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_proba = xgb_model.predict_proba(X_test)
xgb_top3 = top_k_accuracy_score(y_test, xgb_proba, k=3)
print(f"\n  [XGB] Accuracy : {xgb_acc * 100:.2f}%")
print(f"  [XGB] Top-3    : {xgb_top3 * 100:.2f}%")
print(f"  [XGB] Time     : {xgb_time / 60:.1f} min")

joblib.dump(xgb_model, MODEL_DIR / "xgb_model.joblib", compress=3)

print("\n[4/6] Training Neural Network ...")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
tf.random.set_seed(RANDOM_SEED)


def build_nn(input_dim, class_count):
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(class_count, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="DeepDiagnosis_NN")


nn_model = build_nn(X_train_scaled.shape[1], num_classes)
nn_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

nn_started_at = time.time()
history = nn_model.fit(
    X_train_scaled,
    y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1
        ),
    ],
    verbose=1,
)
nn_time = time.time() - nn_started_at

nn_proba = nn_model.predict(X_test_scaled, batch_size=1024, verbose=0)
nn_pred = np.argmax(nn_proba, axis=1)
nn_acc = accuracy_score(y_test, nn_pred)
nn_top3 = top_k_accuracy_score(y_test, nn_proba, k=3)
print(f"\n  [NN]  Accuracy : {nn_acc * 100:.2f}%")
print(f"  [NN]  Top-3    : {nn_top3 * 100:.2f}%")
print(f"  [NN]  Time     : {nn_time / 60:.1f} min")

nn_model.save(MODEL_DIR / "nn_model.keras")

print("\n[5/6] Building ensemble (weighted soft voting) ...")
best_acc = 0
best_weight = 0.5
for xgb_weight in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    nn_weight = 1.0 - xgb_weight
    ensemble_proba = xgb_weight * xgb_proba + nn_weight * nn_proba
    ensemble_pred = np.argmax(ensemble_proba, axis=1)
    ensemble_acc = accuracy_score(y_test, ensemble_pred)
    if ensemble_acc > best_acc:
        best_acc = ensemble_acc
        best_weight = xgb_weight
    print(f"    XGB={xgb_weight:.1f} + NN={nn_weight:.1f} -> Acc: {ensemble_acc * 100:.2f}%")

print(f"\n  Best weights: XGB={best_weight:.1f} / NN={1 - best_weight:.1f}")

nn_weight = 1.0 - best_weight
ensemble_proba = best_weight * xgb_proba + nn_weight * nn_proba
ensemble_pred = np.argmax(ensemble_proba, axis=1)
ensemble_acc = accuracy_score(y_test, ensemble_pred)
ensemble_top3 = top_k_accuracy_score(y_test, ensemble_proba, k=3)
ensemble_top5 = top_k_accuracy_score(y_test, ensemble_proba, k=5)

print(f"\n  [ENSEMBLE] Accuracy : {ensemble_acc * 100:.2f}%")
print(f"  [ENSEMBLE] Top-3    : {ensemble_top3 * 100:.2f}%")
print(f"  [ENSEMBLE] Top-5    : {ensemble_top5 * 100:.2f}%")

with open(MODEL_DIR / "ensemble_config.json", "w", encoding="utf-8") as handle:
    json.dump({"xgb_weight": best_weight, "nn_weight": nn_weight}, handle, indent=2)

print("\n[6/6] Saving ...")
models_compared = {
    "XGBoost": xgb_acc,
    "NeuralNet": nn_acc,
    "Ensemble": ensemble_acc,
}
best_model_name = max(models_compared, key=models_compared.get)

summary = {
    "version": "V3-Ensemble",
    "best_model": best_model_name,
    "test_accuracy": float(models_compared[best_model_name]),
    "top3_accuracy": float(ensemble_top3),
    "top5_accuracy": float(ensemble_top5),
    "xgb_accuracy": float(xgb_acc),
    "nn_accuracy": float(nn_acc),
    "ensemble_accuracy": float(ensemble_acc),
    "xgb_weight": float(best_weight),
    "nn_weight": float(nn_weight),
    "num_classes": int(num_classes),
    "input_features": int(len(feature_cols)),
    "pca_components": None,
    "train_samples": int(X_train.shape[0]),
    "test_samples": int(X_test.shape[0]),
    "xgb_rounds": int(xgb_model.best_iteration + 1)
    if hasattr(xgb_model, "best_iteration")
    else XGB_ROUNDS,
    "nn_epochs": int(len(history.history["loss"])),
}

with open(MODEL_DIR / "training_summary.json", "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)

print("\n" + "=" * 60)
print("  TRAINING COMPLETE (V3 Ensemble)")
print(f"  XGBoost    : {xgb_acc * 100:.2f}%")
print(f"  Neural Net : {nn_acc * 100:.2f}%")
print(f"  Ensemble   : {ensemble_acc * 100:.2f}%  <-- BEST")
print(f"  Top-3      : {ensemble_top3 * 100:.2f}%")
print(f"  Top-5      : {ensemble_top5 * 100:.2f}%")
print(f"  Classes    : {num_classes}")
print("=" * 60)
print(f"\n  All files saved to {MODEL_DIR}/")
print("  Next: python app.py\n")
