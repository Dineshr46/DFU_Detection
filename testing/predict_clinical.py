import joblib
import numpy as np

classes = ["healthy","mild","moderate","severe"]

model = joblib.load("models/clinical_model.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict_clinical(features):

    features = np.array([features])

    features = scaler.transform(features)

    pred_probs = model.predict_proba(features)[0]

    class_id = np.argmax(pred_probs)

    confidence = float(np.max(pred_probs))

    return classes[class_id], confidence, pred_probs