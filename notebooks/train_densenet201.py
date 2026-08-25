# ==============================================================================
# PART 1: SETUP AND DATA LOADING
# ==============================================================================
print("--- Starting Part 1: Setup and Data Loading ---")

# Import all necessary libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet201 # Import DenseNet201
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import os

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# --- Define project constants ---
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
# PART 2: INITIAL MODEL TRAINING
# ==============================================================================
print("\n--- Starting Part 2: Initial Model Training ---")

# --- Load and Modify the DenseNet201 Model ---
base_model = DenseNet201(weights='imagenet', include_top=False, input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))

# Freeze the layers of the base model
for layer in base_model.layers:
    layer.trainable = False

# Add our custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(3, activation='softmax')(x) # 3 classes for your dataset

model_densenet = Model(inputs=base_model.input, outputs=predictions)

# --- Compile the Model ---
model_densenet.compile(optimizer=Adam(learning_rate=0.001),
                       loss='categorical_crossentropy',
                       metrics=['accuracy'])

print("\nModel Summary (Before Fine-Tuning):")
model_densenet.summary()
print("-" * 60)

# --- Train only the new head ---
INITIAL_EPOCHS = 10
print(f"\n🚀 Starting initial training for {INITIAL_EPOCHS} epochs...")
history = model_densenet.fit(
    train_generator,
    epochs=INITIAL_EPOCHS,
    validation_data=validation_generator
)

print("\n✅ Part 2 Complete: Initial training of the model head is finished.")
print("-" * 60)


# ==============================================================================
# PART 3: FINE-TUNING THE MODEL
# ==============================================================================
print("\n--- Starting Part 3: Fine-Tuning ---")

# --- Unfreeze some layers of the base model ---
base_model.trainable = True
# Unfreeze the top 30 layers of DenseNet201
for layer in base_model.layers[:-30]:
    layer.trainable = False

# --- Re-compile the model with a very low learning rate ---
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5) # 0.00001
model_densenet.compile(
    loss='categorical_crossentropy',
    optimizer=optimizer,
    metrics=['accuracy']
)

print("\nModel Summary (After Unfreezing for Fine-Tuning):")
model_densenet.summary()
print("-" * 60)

# --- Continue training (fine-tuning) ---
FINE_TUNE_EPOCHS = 10
total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS

print(f"🚀 Starting fine-tuning for {FINE_TUNE_EPOCHS} more epochs...")
history_fine_tune = model_densenet.fit(
    train_generator,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1], # Start from where we left off
    validation_data=validation_generator
)

print("\n✅ Part 3 Complete: Fine-tuning is finished.")
print("-" * 60)


# ==============================================================================
# PART 4: VISUALIZE RESULTS & SAVE THE MODEL
# ==============================================================================
print("\n--- Starting Part 4: Visualizing and Saving ---")

# --- Combine history from both training phases ---
acc = history.history['accuracy'] + history_fine_tune.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine_tune.history['val_accuracy']
loss = history.history['loss'] + history_fine_tune.history['loss']
val_loss = history.history['val_loss'] + history_fine_tune.history['val_loss']

# --- Visualize ---
plt.figure(figsize=(14, 7))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.axvline(x=INITIAL_EPOCHS-1, color='r', linestyle='--', label='Start Fine-Tuning')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy (DenseNet201)')
plt.xlabel('Epoch')

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.axvline(x=INITIAL_EPOCHS-1, color='r', linestyle='--', label='Start Fine-Tuning')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss (DenseNet201)')
plt.xlabel('Epoch')
plt.show()

# --- Save the Trained Model ---
model_save_path = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/lung_cancer_densenet201_v1.keras'
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
model_densenet.save(model_save_path)

print(f"\n✅ Model saved successfully to: {model_save_path}")
print("\n✅ All steps are complete.")
