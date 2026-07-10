# Diabetic Foot Ulcer Detection System

An AI-powered web application for **Diabetic Foot Ulcer (DFU) detection and severity classification** using deep learning and clinical data. The system assists in the early identification of diabetic foot ulcers by combining image-based analysis with patient clinical information.

## Features

- 📷 Upload foot ulcer images for analysis
- 🤖 Deep learning-based ulcer severity prediction
- 🩺 Clinical data-based risk assessment
- 🔄 Fusion of image and clinical predictions
- 📊 Confidence score for predictions
- 💡 Treatment recommendations based on predicted severity
- 🌐 Interactive Streamlit web interface

---

## Tech Stack

### Frontend
- Streamlit

### Backend
- Python

### Machine Learning
- TensorFlow Lite
- MobileNetV2
- Random Forest

### Libraries
- NumPy
- Pandas
- OpenCV
- Pillow
- Scikit-learn

---

## Project Structure

```text
DFU_Project/
│
├── app.py
├── requirements.txt
├── README.md
├── dfu_model.tflite
├── clinical_model.tflite
├── scaler.json
├── assets/
├── utils/
└── sample_images/
```

---

## Machine Learning Models

### Image Model
- Architecture: MobileNetV2
- Framework: TensorFlow Lite
- Input Size: 224 × 224 RGB images
- Purpose: Ulcer severity classification

### Clinical Model
- Algorithm: Random Forest
- Inputs include:
  - Age
  - Blood Sugar
  - HbA1c
  - Foot Temperature
  - Duration of Diabetes
  - Smoking Status
  - Neuropathy
  - Previous Ulcer History

### Prediction Fusion

The final prediction combines:
- Image prediction
- Clinical prediction
- Confidence-based weighted fusion

This approach improves robustness by leveraging both visual and clinical information.

---

## Predicted Classes

- Normal
- Mild
- Moderate
- Severe

---

## Requirements

- Python 3.10+
- Streamlit
- TensorFlow
- OpenCV
- NumPy
- Pandas
- Pillow

---

## Future Improvements

- Ulcer segmentation using U-Net
- Explainable AI with Grad-CAM
- Multi-image patient monitoring
- Cloud deployment
- Integration with electronic health records
- Mobile application support

---

## License

This project is intended for educational and research purposes only and should not be used as a substitute for professional medical diagnosis.

---

## Author

**Dinesh R**

Computer Science Graduate | Software Engineering & AI/ML Enthusiast
