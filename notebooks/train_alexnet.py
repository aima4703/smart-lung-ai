# ======================================================
# 1) Setup and Data Preparation
# ======================================================
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os

from google.colab import drive
drive.mount('/content/drive')

DATA_DIR = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/dataset/raw/lung_cancer_image_set'
IMG_HEIGHT = 227
IMG_WIDTH = 227
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# ======================================================
# 2) AlexNet Architecture (Manual Build)
# ======================================================
def create_alexnet(input_shape=(227,227,3), num_classes=3):
    model = Sequential()
    model.add(Conv2D(96, (11, 11), strides=4, activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D(pool_size=(3,3), strides=2))

    model.add(Conv2D(256, (5, 5), padding='same', activation='relu'))
    model.add(MaxPooling2D(pool_size=(3,3), strides=2))

    model.add(Conv2D(384, (3, 3), padding='same', activation='relu'))
    model.add(Conv2D(384, (3, 3), padding='same', activation='relu'))
    model.add(Conv2D(256, (3, 3), padding='same', activation='relu'))
    model.add(MaxPooling2D(pool_size=(3,3), strides=2))

    model.add(Flatten())
    model.add(Dense(4096, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(4096, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    return model

alex_model = create_alexnet()
alex_model.compile(
    optimizer=RMSprop(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

alex_model.summary()

# ======================================================
# 3) Train AlexNet
# ======================================================
early = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
reduce = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)

history_alex = alex_model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15,
    callbacks=[early, reduce]
)

# ======================================================
# 4) Save the Model
# ======================================================
save_path = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/alexnet_custom.keras'
os.makedirs(os.path.dirname(save_path), exist_ok=True)
alex_model.save(save_path)
print(f"✅ AlexNet model saved to: {save_path}")

# ======================================================
# 5) Evaluate the AlexNet Model
# ======================================================
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import numpy as np

# Reload the model just to confirm working
alex_loaded = tf.keras.models.load_model(save_path)

# Use the same validation split as test set
test_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Predictions
preds = alex_loaded.predict(test_gen, steps=len(test_gen), verbose=1)
y_true = test_gen.classes
y_pred = np.argmax(preds, axis=1)
class_names = list(test_gen.class_indices.keys())

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))
print("Overall Test Accuracy:", accuracy_score(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8,6))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Normalized Confusion Matrix (AlexNet)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()
