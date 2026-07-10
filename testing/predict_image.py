import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 224

classes = ["healthy","mild","moderate","severe"]

model = tf.keras.models.load_model("models/dfu_mobilenet_model.keras")


def predict_image(image_path):

    img = cv2.imread(image_path)
    img = cv2.resize(img,(IMG_SIZE,IMG_SIZE))

    img = preprocess_input(img)

    img = np.expand_dims(img,axis=0)

    pred = model.predict(img)

    class_id = np.argmax(pred)

    confidence = float(np.max(pred))

    return classes[class_id], confidence, pred