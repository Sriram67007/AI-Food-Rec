import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load model
model = load_model("../models/food_model.h5")

# Class labels (same order as training folders)
classes = ['pizza', 'burger', 'pasta', 'ice_cream', 'salad']

IMG_SIZE = 224

def predict_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, [1, IMG_SIZE, IMG_SIZE, 3])

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    print(f"Predicted Food: {classes[class_index]}")
    print(f"Confidence: {confidence:.2f}")

# Example
predict_image("sample.jpg")