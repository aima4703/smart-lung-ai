# ==============================================================================
# PART 1: SETUP AND DATA LOADING
# ==============================================================================
print("--- Starting Part 1: Setup and Data Loading ---")

# Import all necessary libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import os

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# --- Define project constants with the CORRECTED PATH ---
# This path points directly to the folder containing your class subdirectories
# ('lung_aca', 'lung_n_benign', 'lung_scc').
LUNG_DATA_DIR = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/dataset/raw/lung_cancer_image_set'

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
BATCH_SIZE = 32

print(f"\nData directory is set to: {LUNG_DATA_DIR}")

# --- Create Data Generators ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# --- Load Data from Directory ---
train_generator = train_datagen.flow_from_directory(
    LUNG_DATA_DIR,
    target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = validation_datagen.flow_from_directory(
    LUNG_DATA_DIR,
    target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

print("\n✅ Part 1 Complete: Data is loaded and prepared.")
print("-" * 60)

# ==============================================================================
# PART 2: MODEL DEVELOPMENT AND TRAINING
# ==============================================================================
print("\n--- Starting Part 2: Model Development and Training ---")

# --- Load and Modify the Model ---
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))

for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(3, activation='softmax')(x) # 3 classes

model = Model(inputs=base_model.input, outputs=predictions)

# --- Compile the Model ---
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("\nModel Summary:")
model.summary()
print("-" * 60)

# --- Train the Model ---
EPOCHS = 15
print(f"\n🚀 Starting model training for {EPOCHS} epochs...")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator
)

print("\n✅ Part 2 Complete: Model training is finished.")
print("-" * 60)

# ==============================================================================
# PART 3: VISUALIZE RESULTS
# ==============================================================================
print("\n--- Starting Part 3: Visualizing Training Results ---")

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(EPOCHS)

plt.figure(figsize=(14, 7))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

print("\n✅ All steps are complete.")

Saved Model
model_save_path = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/lung_cancer_resnet50_v1.keras'

os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

# Save the model
model.save(model_save_path)

print(f"✅ Model saved successfully to: {model_save_path}")
