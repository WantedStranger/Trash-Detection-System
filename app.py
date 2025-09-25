import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image
import os

# ---------------------------
# Path to model file
# ---------------------------
MODEL_PATH = r"C:\Users\ASUS\Documents\WasteProject\waste_classifier_model.h5"

# Check if model file exists
if not os.path.exists(r"C:\Users\ASUS\Documents\WasteProject\waste_classifier_model.h5"):
    st.error(f"Model file not found at: {r"C:\Users\ASUS\Documents\WasteProject\waste_classifier_model.h5"}")
    st.stop()

# Load trained model
model = load_model(r"C:\Users\ASUS\Documents\WasteProject\waste_classifier_model.h5")

# Class labels (match your dataset)
class_labels = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Waste Classification Demo 🌱")
st.write("Upload an image of waste and the model will classify it!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    # Preprocess image
    img = img.resize((128,128))
    img_array = img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prediction
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    class_name = class_labels[class_idx]
    confidence = prediction[0][class_idx]*100
    
    st.write(f"**Predicted Class:** {class_name}")
    st.write(f"**Confidence:** {confidence:.2f}%")
