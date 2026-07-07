import os
import numpy as np
import tensorflow as tf
import pickle
from preprocessing.image_processing import preprocess_image_pipeline, resize_image

# Paths
MODEL_DIR = r"C:\Users\rajsh\Desktop\Breast_Cancer\model"

# Cache loaded models to avoid loading them repeatedly
_models = {}

def get_model(model_name):
    """
    Get a model by name. Load from disk and cache if not already loaded.
    """
    if model_name in _models:
        return _models[model_name]
        
    if model_name == "VGG16 Transfer Learning":
        path = os.path.join(MODEL_DIR, "vgg16_breast_cancer.h5")
        if os.path.exists(path):
            _models[model_name] = tf.keras.models.load_model(path)
        else:
            raise FileNotFoundError(f"Model file not found: {path}")
            
    elif model_name == "Custom CNN":
        path = os.path.join(MODEL_DIR, "custom_cnn_breast_cancer.h5")
        if os.path.exists(path):
            _models[model_name] = tf.keras.models.load_model(path)
        else:
            raise FileNotFoundError(f"Model file not found: {path}")
            
    elif model_name == "Random Forest (Baseline)":
        path = os.path.join(MODEL_DIR, "random_forest_breast_cancer.pkl")
        if os.path.exists(path):
            with open(path, 'rb') as f:
                _models[model_name] = pickle.load(f)
        else:
            raise FileNotFoundError(f"Model file not found: {path}")
            
    return _models[model_name]

def run_prediction(image_path, model_name="VGG16 Transfer Learning"):
    """
    Predict breast cancer class from ultrasound scan.
    Returns:
        - prediction_class: "Benign" or "Malignant"
        - confidence: confidence score (percentage float, e.g. 98.5)
        - preprocessed_img: preprocessed image (numpy array, uint8) for UI display
        - segmented_img: Otsu segmented image (numpy array, uint8) for UI display
    """
    model = get_model(model_name)
    
    if "Random Forest" in model_name:
        # Load and preprocess with 64x64 target size
        _, prep_img_64, norm_img_64, _ = preprocess_image_pipeline(image_path, target_size=(64, 64))
        # Flatten feature vector
        features = norm_img_64.flatten().reshape(1, -1)
        
        # Predict probability
        probs = model.predict_proba(features)[0]
        class_idx = np.argmax(probs)
        confidence = float(probs[class_idx]) * 100.0
        
        # For display, get a 224x224 version
        _, preprocessed_display, _, segmented_display = preprocess_image_pipeline(image_path, target_size=(224, 224))
        
    else:
        # Load and preprocess with 224x224 target size
        _, preprocessed_display, norm_img, segmented_display = preprocess_image_pipeline(image_path, target_size=(224, 224))
        # Add batch dimension
        batch = np.expand_dims(norm_img, axis=0)
        
        # Predict
        probs = model.predict(batch, verbose=0)[0]
        class_idx = np.argmax(probs)
        confidence = float(probs[class_idx]) * 100.0
        
    class_name = "Benign" if class_idx == 0 else "Malignant"
    
    return class_name, round(confidence, 1), preprocessed_display, segmented_display
