import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Concatenate
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# Function to load image/mask pairs from nested patient folders
def load_data_from_files(base_dir, img_size=(256, 256)):
    images, masks = [], []

    for patient in os.listdir(base_dir):
        patient_path = os.path.join(base_dir, patient)
        if not os.path.isdir(patient_path):
            continue

        files = os.listdir(patient_path)

        for file in files:
            if "_mask" in file or not file.endswith(".tif"):
                continue  # Skip masks or non-tif files

            image_path = os.path.join(patient_path, file)
            mask_path = image_path.replace(".tif", "_mask.tif")

            if not os.path.exists(mask_path):
                print(f"[SKIP] No mask for {file}")
                continue

            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                print(f"[SKIP] Failed to read {file}")
                continue

            img = cv2.resize(img, img_size)
            mask = cv2.resize(mask, img_size)

            images.append(img)
            masks.append(mask)

    print(f"[INFO] Loaded {len(images)} images and {len(masks)} masks.")
    X = np.expand_dims(np.array(images) / 255.0, axis=-1)
    Y = np.expand_dims((np.array(masks) > 127).astype(np.float32), axis=-1)
    return X, Y

# U-Net architecture definition
def unet(input_shape=(256, 256, 1)):
    inputs = Input(shape=input_shape)

    # Downsampling 
    c1 = Conv2D(16, 3, activation='relu', padding='same')(inputs)
    c1 = Conv2D(16, 3, activation='relu', padding='same')(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(32, 3, activation='relu', padding='same')(p1)
    c2 = Conv2D(32, 3, activation='relu', padding='same')(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(64, 3, activation='relu', padding='same')(p2)
    c3 = Conv2D(64, 3, activation='relu', padding='same')(c3)

    # Upsampling
    u1 = UpSampling2D()(c3)
    u1 = Concatenate()([u1, c2])
    c4 = Conv2D(32, 3, activation='relu', padding='same')(u1)
    c4 = Conv2D(32, 3, activation='relu', padding='same')(c4)

    u2 = UpSampling2D()(c4)
    u2 = Concatenate()([u2, c1])
    c5 = Conv2D(16, 3, activation='relu', padding='same')(u2)
    c5 = Conv2D(16, 3, activation='relu', padding='same')(c5)

    output = Conv2D(1, 1, activation='sigmoid')(c5)

    return Model(inputs, output)

# Set your dataset directory path
dataset_path = r"C:\Users\DELL\Downloads\mri_dataset\kaggle_3m"

# Load and preprocess data
X, Y = load_data_from_files(dataset_path)

if len(X) == 0:
    print("[FATAL] No images loaded. Check dataset structure.")
    exit()

# Split data into train and validation sets
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"[INFO] Training on {len(X_train)} samples, validating on {len(X_val)} samples.")

# Compile and train U-Net model
model = unet()
model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])

print("[INFO] Starting training...")
model.fit(X_train, Y_train, validation_data=(X_val, Y_val), epochs=10, batch_size=8)

# Save the trained model
model.save("unet_brain_tumor.h5")
print("✅ Training complete. Model saved as 'unet_brain_tumor.h5'")
