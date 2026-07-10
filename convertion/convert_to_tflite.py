import tensorflow as tf

# -------------------------------
# LOAD MODEL
# -------------------------------
model = tf.keras.models.load_model("models/dfu_mobilenet_model.keras")

# -------------------------------
# CONVERT TO TFLITE (SAFE VERSION)
# -------------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 🔥 FORCE ANDROID COMPATIBILITY
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS
]

# 🔥 FORCE FLOAT32 (avoid quantization issues)
converter.inference_input_type = tf.float32
converter.inference_output_type = tf.float32

# Optional optimization (safe)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# 🔥 IMPORTANT (prevents conversion bugs)
converter._experimental_lower_tensor_list_ops = False

tflite_model = converter.convert()

# -------------------------------
# SAVE MODEL
# -------------------------------
with open("tflite_models/image_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Image TFLite model saved successfully!")