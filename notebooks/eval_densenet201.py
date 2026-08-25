# ==============================================================================
# STEP 1: SETUP AND CREATE THE TEST SET
# ==============================================================================
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# --- Define Paths and Constants ---
LUNG_DATA_DIR = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/dataset/raw/lung_cancer_image_set'
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
BATCH_SIZE = 32

# --- Create a generator for your validation/test data ---
# shuffle=False is CRITICAL for ensuring predictions and labels line up correctly.
test_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

test_generator = test_datagen.flow_from_directory(
    LUNG_DATA_DIR,
    target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation', # Use the 20% validation split as your test data
    shuffle=False
)

print(f"✅ Created a dedicated test set with {test_generator.n} images.")
print("-" * 60)


# ==============================================================================
# STEP 2: LOAD MODEL AND GET PREDICTIONS
# ==============================================================================
# Load your saved model
# Update this line to load the new DenseNet201 model
model_path = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/lung_cancer_densenet201_v1.keras'
model = tf.keras.models.load_model(model_path)
print("✅ Model loaded successfully.")

# Get predictions from the model
print("--- Generating predictions on the test set... ---")
predictions = model.predict(test_generator, steps=len(test_generator), verbose=1)

# Get true labels from the generator
y_true = test_generator.classes

# Convert predictions from probabilities to class labels (0, 1, or 2)
y_pred = np.argmax(predictions, axis=1)

# Get the class names
class_names = list(test_generator.class_indices.keys())

print("\n✅ Predictions and true labels are ready.")
print("-" * 60)


# ==============================================================================
# STEP 3: CREATE DISTINCTION-LEVEL REPORTS
# ==============================================================================
# --- 1. Classification Report ---
print("Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))
print("-" * 60)

# --- 2. Confusion Matrix ---
print("Confusion Matrix:\n")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()
