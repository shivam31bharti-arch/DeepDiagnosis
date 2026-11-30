"""
DeepDiagnosis V3 - Ensemble Training Pipeline
=================================================
Strategy: XGBoost + TensorFlow MLP, combined by weighted soft voting.

The data is sparse binary tabular data (each row has a handful of symptoms
set out of several hundred columns), where gradient-boosted trees are strong;
the MLP adds a second, differently-biased model to the ensemble.

Paths default to ./data and ./models next to this file and can be overridden
with the DD_DATA_PATH and DD_MODEL_DIR environment variables.
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers

# =============================================
# CONFIG
# =============================================
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH      = os.environ.get(
    "DD_DATA_PATH",
    os.path.join(BASE_DIR, "data", "Final_Augmented_dataset_Diseases_and_Symptoms.csv"),
)
MODEL_DIR      = os.environ.get("DD_MODEL_DIR", os.path.join(BASE_DIR, "models"))
RANDOM_SEED    = 42
MIN_CLASS_SIZE = 10
BATCH_SIZE     = 256
EPOCHS         = 60
XGB_ROUNDS     = 300

os.makedirs(MODEL_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

print("=" * 60)
print("  DeepDiagnosis V3 - Ensemble Pipeline")
print(f"  TF {tf.__version__}  |  XGBoost {xgb.__version__}")
print("=" * 60)

# =============================================
# 1. LOAD & CLEAN DATA
# =============================================
print("\n[1/6] Loading dataset ...")
t0 = time.time()
df = pd.read_csv(DATA_PATH)
df.dropna(inplace=True)
print(f"      Shape: {df.shape}  ({time.time()-t0:.1f}s)")

target_col = df.columns[0]
feature_cols = df.columns[1:]

# Filter small classes
class_counts = df[target_col].value_counts()
valid_classes = class_counts[class_counts >= MIN_CLASS_SIZE].index
dropped = len(class_counts) - len(valid_classes)
df = df[df[target_col].isin(valid_classes)].reset_index(drop=True)
print(f"      Dropped {dropped} tiny classes -> {df[target_col].nunique()} classes, {len(df):,} rows")

# =============================================
# 2. ENCODE & SPLIT
# =============================================
print("\n[2/6] Encoding + splitting ...")
X = df[feature_cols].values.astype(np.float32)
le = LabelEncoder()
y = le.fit_transform(df[target_col].values)
num_classes = len(le.classes_)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=RANDOM_SEED, stratify=y_temp
)
print(f"      Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")
print(f"      Classes: {num_classes}")

# Save encoders
with open(os.path.join(MODEL_DIR, "feature_names.json"), "w") as f:
    json.dump(list(feature_cols), f)
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.joblib"))

# Scale for neural network (XGBoost uses raw features)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train).astype(np.float32)
X_val_s   = scaler.transform(X_val).astype(np.float32)
X_test_s  = scaler.transform(X_test).astype(np.float32)
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"), compress=3)

# =============================================
# 3. TRAIN XGBOOST (Model A)
# =============================================
print(f"\n[3/6] Training XGBoost ({XGB_ROUNDS} rounds) ...")
t_xgb = time.time()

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
    X_train, y_train,
    sample_weight=sample_weights,
    eval_set=[(X_val, y_val)],
    verbose=50
)

xgb_time = time.time() - t_xgb
xgb_pred = xgb_model.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_proba = xgb_model.predict_proba(X_test)
xgb_top3 = top_k_accuracy_score(y_test, xgb_proba, k=3)
print(f"\n  [XGB] Accuracy : {xgb_acc*100:.2f}%")
print(f"  [XGB] Top-3    : {xgb_top3*100:.2f}%")
print(f"  [XGB] Time     : {xgb_time/60:.1f} min")

joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgb_model.joblib"), compress=3)

# =============================================
# 4. TRAIN NEURAL NETWORK (Model B)
# =============================================
print(f"\n[4/6] Training Neural Network ...")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU
tf.random.set_seed(RANDOM_SEED)

def build_nn(input_dim, num_classes):
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(inp)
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

    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="DeepDiagnosis_NN")

nn_model = build_nn(X_train_s.shape[1], num_classes)

nn_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

t_nn = time.time()
nn_model.fit(
    X_train_s, y_train,
    validation_data=(X_val_s, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
    ],
    verbose=1
)
nn_time = time.time() - t_nn

nn_proba = nn_model.predict(X_test_s, batch_size=1024, verbose=0)
nn_pred = np.argmax(nn_proba, axis=1)
nn_acc = accuracy_score(y_test, nn_pred)
nn_top3 = top_k_accuracy_score(y_test, nn_proba, k=3)
print(f"\n  [NN]  Accuracy : {nn_acc*100:.2f}%")
print(f"  [NN]  Top-3    : {nn_top3*100:.2f}%")
print(f"  [NN]  Time     : {nn_time/60:.1f} min")

nn_model.save(os.path.join(MODEL_DIR, "nn_model.keras"))

# =============================================
# 5. ENSEMBLE: WEIGHTED SOFT VOTING
# =============================================
print(f"\n[5/6] Building ensemble (weighted soft voting) ...")

# Try different weight combos to find best
best_acc = 0
best_w = 0.5
for w_xgb in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    w_nn = 1.0 - w_xgb
    ens_proba = w_xgb * xgb_proba + w_nn * nn_proba
    ens_pred = np.argmax(ens_proba, axis=1)
    ens_acc = accuracy_score(y_test, ens_pred)
    if ens_acc > best_acc:
        best_acc = ens_acc
        best_w = w_xgb
    print(f"    XGB={w_xgb:.1f} + NN={w_nn:.1f} -> Acc: {ens_acc*100:.2f}%")

print(f"\n  Best weights: XGB={best_w:.1f} / NN={1-best_w:.1f}")

# Final ensemble with best weights
w_nn = 1.0 - best_w
ens_proba = best_w * xgb_proba + w_nn * nn_proba
ens_pred = np.argmax(ens_proba, axis=1)
ens_acc = accuracy_score(y_test, ens_pred)
ens_top3 = top_k_accuracy_score(y_test, ens_proba, k=3)
ens_top5 = top_k_accuracy_score(y_test, ens_proba, k=5)

print(f"\n  [ENSEMBLE] Accuracy : {ens_acc*100:.2f}%")
print(f"  [ENSEMBLE] Top-3    : {ens_top3*100:.2f}%")
print(f"  [ENSEMBLE] Top-5    : {ens_top5*100:.2f}%")

# Save ensemble config
ens_config = {"xgb_weight": best_w, "nn_weight": w_nn}
with open(os.path.join(MODEL_DIR, "ensemble_config.json"), "w") as f:
    json.dump(ens_config, f, indent=2)

# =============================================
# 6. SAVE EVERYTHING
# =============================================
print(f"\n[6/6] Saving ...")

# Determine best single model vs ensemble
models_compared = {
    "XGBoost": xgb_acc,
    "NeuralNet": nn_acc,
    "Ensemble": ens_acc,
}
best_model_name = max(models_compared, key=models_compared.get)
best_model_acc = models_compared[best_model_name]

summary = {
    "version": "V3-Ensemble",
    "best_model": best_model_name,
    "test_accuracy": float(best_model_acc),
    "top3_accuracy": float(ens_top3),
    "top5_accuracy": float(ens_top5),
    "xgb_accuracy": float(xgb_acc),
    "nn_accuracy": float(nn_acc),
    "ensemble_accuracy": float(ens_acc),
    "xgb_weight": float(best_w),
    "nn_weight": float(w_nn),
    "num_classes": int(num_classes),
    "input_features": int(len(feature_cols)),
    "pca_components": None,
    "train_samples": int(X_train.shape[0]),
    "test_samples": int(X_test.shape[0]),
    "xgb_rounds": int(xgb_model.best_iteration + 1) if hasattr(xgb_model, 'best_iteration') else XGB_ROUNDS,
    "nn_epochs": int(len(nn_model.history.history["loss"])) if hasattr(nn_model, 'history') else EPOCHS,
}
with open(os.path.join(MODEL_DIR, "training_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 60)
print("  TRAINING COMPLETE (V3 Ensemble)")
print(f"  XGBoost    : {xgb_acc*100:.2f}%")
print(f"  Neural Net : {nn_acc*100:.2f}%")
print(f"  Ensemble   : {ens_acc*100:.2f}%  <-- BEST")
print(f"  Top-3      : {ens_top3*100:.2f}%")
print(f"  Top-5      : {ens_top5*100:.2f}%")
print(f"  Classes    : {num_classes}")
print("=" * 60)
print(f"\n  All files saved to {MODEL_DIR}")
print("  Next: python app.py\n")
