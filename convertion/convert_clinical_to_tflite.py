import joblib
import numpy as np
import tensorflow as tf
import json

# -------------------------------
# LOAD EXISTING MODEL + SCALER
# -------------------------------

model = joblib.load("models/clinical_model.pkl")
scaler = joblib.load("models/scaler.pkl")

print("Model loaded:", type(model))

# -------------------------------
# CREATE SYNTHETIC DATA
# -------------------------------

# Since sklearn model cannot convert directly,
# we generate training data to mimic it.

np.random.seed(42)

X = np.random.rand(5000, 8) * 100   # random clinical values

# scale inputs
X_scaled = scaler.transform(X)

# get predictions from original model
y_probs = model.predict_proba(X_scaled)

# -------------------------------
# BUILD SMALL TF MODEL
# -------------------------------

tf_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(8,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(4, activation="softmax")
])

tf_model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------------
# TRAIN TF MODEL TO MIMIC SKLEARN
# -------------------------------

tf_model.fit(
    X_scaled,
    y_probs,
    epochs=40,
    batch_size=32
)

# -------------------------------
# SAVE TF MODEL
# -------------------------------

tf_model.save("models/clinical_tf_model.keras")

# -------------------------------
# CONVERT TO TFLITE (FIXED)
# -------------------------------

converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)

# 🔥 VERY IMPORTANT FIX
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]

# Optional but recommended
converter._experimental_lower_tensor_list_ops = False

converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open("tflite_models/clinical_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Clinical TFLite model saved (FIXED)")

# -------------------------------
# EXPORT SCALER
# -------------------------------

scaler_data = {
    "mean": scaler.mean_.tolist(),
    "std": scaler.scale_.tolist()
}

with open("tflite_models/scaler.json","w") as f:
    json.dump(scaler_data,f)

print("Scaler exported")