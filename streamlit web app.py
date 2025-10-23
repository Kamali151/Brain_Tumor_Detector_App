# app.py

import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

st.title("🧠 Brain Tumor Segmentation (Advanced)")

uploaded_file = st.file_uploader("Upload a Brain MRI Image", type=["png", "jpg", "jpeg"])
model = load_model("unet_brain_tumor.h5")

def preprocess(img):
    img = cv2.resize(img, (256, 256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=(0, -1))

def overlay_mask(image, mask):
    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
    heatmap = (mask * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.7, heatmap, 0.3, 0)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(image, caption="Original MRI", use_column_width=True)

    preprocessed = preprocess(image)
    pred_mask = model.predict(preprocessed)[0, :, :, 0]
    pred_mask = (pred_mask > 0.5).astype(np.uint8)

    overlay = overlay_mask(image, pred_mask)
    st.image(overlay, caption="Tumor Region Highlighted", use_column_width=True)
