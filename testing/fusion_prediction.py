from testing.predict_image import predict_image
from testing.predict_clinical import predict_clinical
import numpy as np

def fusion_predict(image_path, clinical_data):

    img_class, img_conf, img_probs = predict_image(image_path)
    clin_class, clin_conf, clin_probs = predict_clinical(clinical_data)

    print("Image Prediction:", img_class, img_conf, img_probs)
    print("Clinical Prediction:", clin_class, clin_conf, clin_probs)

    img_probs = np.array(img_probs)
    clin_probs = np.array(clin_probs)

    # Confidence Weighted Fusion
    total_conf = img_conf + clin_conf

    image_weight = img_conf / total_conf
    clinical_weight = clin_conf / total_conf

    fusion_probs = (img_probs * image_weight) + (clin_probs * clinical_weight)

    classes = ["healthy","mild","moderate","severe"]

    final_index = np.argmax(fusion_probs)
    final_class = classes[final_index]

    return final_class, fusion_probs