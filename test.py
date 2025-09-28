import os
import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image


model_path = "knn_banana_disease.pkl"


if not os.path.exists(model_path):
    raise FileNotFoundError("❌ Trained KNN model not found! Please run training script first.")

print("📥 Loading saved KNN model...")
knn = joblib.load(model_path)


base_model = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False, pooling="avg")


class_labels = [
    "Augmented Banana Black Sigatoka Disease",
    "Augmented Banana Bract Mosaic Virus Disease",
    "Augmented Banana Healthy Leaf",
    "Augmented Banana Insect Pest Disease",
    "Augmented Banana Moko Disease",
    "Augmented Banana Panama Disease",
    "Augmented Banana Yellow Sigatoka Disease"
]



def preprocess_image(img_path):
    """Load and preprocess an image for MobileNetV2 feature extraction."""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_disease(img_path):
    """Predict disease from image path."""
    img_array = preprocess_image(img_path)
    features = base_model.predict(img_array) 
    pred_class = knn.predict(features)[0]
    confidence = np.max(knn.predict_proba(features)) * 100
    return class_labels[pred_class], confidence

if __name__ == "__main__":
    img_path = input("📷 Enter image path to test: ").strip()

    if not os.path.exists(img_path):
        print("❌ File not found.")
    else:
        disease, conf = predict_disease(img_path)
        print(f"\n✅ Predicted Disease: {disease}")
        print(f"🔮 Confidence: {conf:.2f}%")
