{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "661ea1e4-cf75-40bc-8b57-b4406cc8ff64",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "WARNING:absl:Compiled the loaded model, but the compiled metrics have yet to be built. `model.compile_metrics` will be empty until you train or evaluate the model.\n",
      "2025-09-25 19:11:34.279 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.281 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.290 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.295 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.299 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.301 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.308 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.313 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.317 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.321 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.326 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
      "2025-09-25 19:11:34.331 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n"
     ]
    }
   ],
   "source": [
    "import streamlit as st\n",
    "from tensorflow.keras.models import load_model\n",
    "from tensorflow.keras.preprocessing.image import img_to_array\n",
    "import numpy as np\n",
    "from PIL import Image\n",
    "import os\n",
    "\n",
    "# ---------------------------\n",
    "# Path to model file\n",
    "# ---------------------------\n",
    "MODEL_PATH = os.path.join(os.getcwd(), \"waste_classifier_model.h5\")\n",
    "\n",
    "# Check if model file exists\n",
    "if not os.path.exists(r\"C:\\Users\\ASUS\\waste_classifier_model.h5\"):\n",
    "    st.error(f\"Model file not found at: {r\"C:\\Users\\ASUS\\Documents\\WasteProject\\waste_classifier_model.h5\"}\")\n",
    "    st.stop()\n",
    "\n",
    "# Load trained model\n",
    "model = load_model(r\"C:\\Users\\ASUS\\Documents\\WasteProject\\waste_classifier_model.h5\")\n",
    "\n",
    "# Class labels (match your dataset)\n",
    "class_labels = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']\n",
    "\n",
    "# ---------------------------\n",
    "# Streamlit UI\n",
    "# ---------------------------\n",
    "st.title(\"Waste Classification Demo 🌱\")\n",
    "st.write(\"Upload an image of waste and the model will classify it!\")\n",
    "\n",
    "uploaded_file = st.file_uploader(\"Choose an image...\", type=[\"jpg\",\"jpeg\",\"png\"])\n",
    "\n",
    "if uploaded_file is not None:\n",
    "    img = Image.open(uploaded_file)\n",
    "    st.image(img, caption='Uploaded Image', use_column_width=True)\n",
    "    \n",
    "    # Preprocess image\n",
    "    img = img.resize((128,128))\n",
    "    img_array = img_to_array(img)/255.0\n",
    "    img_array = np.expand_dims(img_array, axis=0)\n",
    "    \n",
    "    # Prediction\n",
    "    prediction = model.predict(img_array)\n",
    "    class_idx = np.argmax(prediction)\n",
    "    class_name = class_labels[class_idx]\n",
    "    confidence = prediction[0][class_idx]*100\n",
    "    \n",
    "    st.write(f\"**Predicted Class:** {class_name}\")\n",
    "    st.write(f\"**Confidence:** {confidence:.2f}%\")\n"
   ]
  },
  {
   "cell_type": "code",
   "id": "3f3e973f-417d-42df-936c-ab6fe356b923",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
