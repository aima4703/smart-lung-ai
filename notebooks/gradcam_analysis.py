# ==============================================================================
# STEP 1: INSTALL LIME AND SETUP
# ==============================================================================
print("--- Installing and importing libraries... ---")
!pip install lime

import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

print("✅ Setup complete.")
print("-" * 60)

# ==============================================================================
# STEP 2: LOAD YOUR MODEL AND AN IMAGE TO EXPLAIN
# ==============================================================================
print("--- Loading model and test image... ---")

model_path = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/lung_cancer_resnet50_v1.keras'
model = tf.keras.models.load_model(model_path)

image_path = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/dataset/raw/lung_cancer_image_set/adenocarcinoma/0006.jpg' 

print("✅ Model and image loaded.")
print("-" * 60)

# ==============================================================================
# STEP 3: GENERATE AND VISUALIZE THE EXPLANATION
# ==============================================================================
print("--- Generating LIME explanation... ---")

def get_image(path):
    img = image.load_img(path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0 
    return x

def predict_fn(images):
    return model.predict(images)

img_to_explain = get_image(image_path)

explainer = lime_image.LimeImageExplainer()

explanation = explainer.explain_instance(
    img_to_explain[0].astype('double'),
    predict_fn,
    top_labels=1,
    hide_color=0,
    num_samples=1000 
)

print("✅ Explanation generated. Displaying result...")
temp, mask = explanation.get_image_and_mask(
    explanation.top_labels[0],
    positive_only=True, 
    num_features=5,
    hide_rest=True
)

plt.imshow(mark_boundaries(temp / 2 + 0.5, mask))
plt.title("LIME Explanation: Positive Regions for Prediction")
plt.axis('off')
plt.show()
