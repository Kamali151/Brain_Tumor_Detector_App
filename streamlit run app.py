# app.py
import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image
import os
from datetime import datetime

# --- Streamlit Page Setup ---
st.set_page_config(page_title="🧠 Brain Tumor Detector", layout="wide")

st.title("🧠 Brain Tumor Segmentation using U-Net")
st.markdown("Upload a grayscale MRI image — the model will detect tumor region, confidence, and tumor area percentage.")

# --- Create Folder to Save Uploaded Files ---
UPLOAD_DIR = "uploaded_images"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Load Trained Model ---
@st.cache_resource
def load_unet_model():
    model = load_model("unet_brain_tumor.h5", compile=False)
    return model

model = load_unet_model()

# --- Image Upload Section ---
uploaded_file = st.file_uploader("📤 Upload Brain MRI Image", type=["jpg", "jpeg", "png", "tif"])

def preprocess_image(file_path):
    """Convert to grayscale, resize to 256x256, normalize."""
    image = Image.open(file_path).convert("L")  # convert to grayscale
    img_array = np.array(image)
    img_resized = cv2.resize(img_array, (256, 256))
    img_normalized = img_resized / 255.0
    img_input = np.expand_dims(img_normalized, axis=(0, -1))  # shape: (1, 256, 256, 1)
    return img_array, img_input

if uploaded_file is not None:
    # Save uploaded file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{uploaded_file.name}"
    file_path = os.path.join(UPLOAD_DIR, filename)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"📁 Image saved successfully: `{file_path}`")

    # Preprocess image
    orig_image, img_input = preprocess_image(file_path)
    st.image(orig_image, caption="Uploaded MRI Image", use_container_width=True)

    # --- Prediction ---
    with st.spinner("🧠 Detecting tumor..."):
        prediction = model.predict(img_input)[0, :, :, 0]

        # Binary mask (threshold = 0.5)
        mask = (prediction > 0.5).astype(np.uint8)

        # Confidence (average probability of predicted tumor region)
        tumor_pixels = prediction[mask == 1]
        confidence = float(np.mean(tumor_pixels) * 100) if len(tumor_pixels) > 0 else 0

        # Tumor percentage
        tumor_area = np.sum(mask)
        total_area = mask.size
        tumor_percentage = (tumor_area / total_area) * 100

    # Resize mask back to original size
    mask_resized = cv2.resize(mask, (orig_image.shape[1], orig_image.shape[0]))
    mask_rgb = np.dstack([mask_resized * 255] * 3)

    # Overlay mask on original grayscale image (convert to RGB)
    orig_rgb = cv2.cvtColor(orig_image, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(orig_rgb, 0.7, mask_rgb, 0.3, 0)

    # Save outputs
    mask_path = os.path.join(UPLOAD_DIR, f"{timestamp}_mask.png")
    overlay_path = os.path.join(UPLOAD_DIR, f"{timestamp}_overlay.png")
    cv2.imwrite(mask_path, mask_resized * 255)
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # --- Display Results ---
    st.subheader("🧩 Detection Results")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(orig_image, caption="Original MRI", use_container_width=True)
    with col2:
        st.image(mask_resized * 255, caption="Predicted Mask", use_container_width=True)
    with col3:
        st.image(overlay, caption="Tumor Highlighted", use_container_width=True)

    # --- Metrics ---
    st.markdown(f"### 🎯 **Tumor Confidence:** {confidence:.2f}%")
    st.markdown(f"### 🩸 **Tumor Detected Area:** {tumor_percentage:.2f}% of the brain image")

    # --- Interpretation ---
    if tumor_percentage < 1:
        st.success("✅ No significant tumor detected.")
    elif tumor_percentage < 5:
        st.info("🟡 Small tumor region detected. Moderate confidence.")
    else:
        st.warning("🔴 Large tumor region detected. Consult a specialist immediately!")

else:
    st.info("👆 Please upload a brain MRI image to begin.")
