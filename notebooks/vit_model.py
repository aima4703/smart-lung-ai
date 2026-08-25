# ==============================================================================
# PART 1: SETUP & IMPORTS
# ==============================================================================
print("--- 1. Setting up the environment ---")

import torch
import timm
import os
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm.auto import tqdm
from google.colab import drive

# Mount Google Drive to access the dataset
drive.mount('/content/drive')
print("-" * 60)

# ==============================================================================
# PART 2: CONFIGURATION & HYPERPARAMETERS (FINAL RECOMMENDED VERSION)
# ==============================================================================
print("--- 2. Defining Configuration and Hyperparameters ---")

DATA_DIR = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/dataset/raw/lung_cancer_image_set'
MODEL_NAME = 'vit_base_patch16_224'
NUM_CLASSES = 3
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4

# Using a fixed number of epochs to ensure a realistic generalization gap
NUM_EPOCHS = 8

MODEL_SAVE_PATH = '/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/ViT_Final_Report_Model.pth'
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

print(f"Model will be saved to: {MODEL_SAVE_PATH}")
print("-" * 60)

# ==============================================================================
# PART 3: DATA PREPARATION & AUGMENTATION
# ==============================================================================
print("--- 3. Preparing Data Loaders and Augmentations ---")

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

full_dataset_with_aug = datasets.ImageFolder(DATA_DIR, transform=data_transforms['train'])
full_dataset_no_aug = datasets.ImageFolder(DATA_DIR, transform=data_transforms['val'])

total_size = len(full_dataset_with_aug)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

generator = torch.Generator().manual_seed(42)
train_indices, val_indices, test_indices = torch.utils.data.random_split(
    range(total_size),
    [train_size, val_size, test_size],
    generator=generator
)

train_dataset = Subset(full_dataset_with_aug, train_indices)
val_dataset = Subset(full_dataset_no_aug, val_indices)
test_dataset = Subset(full_dataset_no_aug, test_indices)

dataloaders = {
    'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
    'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
    'test': DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
}
dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset), 'test': len(test_dataset)}
class_names = full_dataset_with_aug.classes

print(f"Class names: {class_names}")
print(f"Dataset sizes: {dataset_sizes}")
print("-" * 60)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print("-" * 60)

# ==============================================================================
# PART 4: MODEL LOADING & DEFINITION
# ==============================================================================
print(f"--- 4. Loading Pre-trained Vision Transformer ({MODEL_NAME}) ---")

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES,
    drop_rate=0.4  # Using strong dropout for regularization
)
model = model.to(device)

print("Model loaded with increased dropout and moved to device.")
print("-" * 60)

# ==============================================================================
# PART 5: TRAINING SCRIPT (NO EARLY STOPPING)
# ==============================================================================
def train_model(model, criterion, optimizer, scheduler, num_epochs=8):
    since = time.time()
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            running_loss, running_corrects = 0.0, 0
            progress_bar = tqdm(dataloaders[phase], desc=f'{phase.capitalize()} Epoch {epoch+1}')

            for inputs, labels in progress_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                    if phase == 'train':
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                progress_bar.set_postfix(loss=loss.item())

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())
            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        scheduler.step()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')

    print("Saving final model...")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)

    return model, history

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

print("--- 5. Starting Training ---")
model_ft, history = train_model(model, criterion, optimizer, scheduler, num_epochs=NUM_EPOCHS)
print("-" * 60)

# ==============================================================================
# PART 6: COMPREHENSIVE EVALUATION & VISUALIZATION
# ==============================================================================
print("--- 6. Visualizing Results and Evaluating on Test Set ---")

def plot_history(history):
    acc, val_acc = history['train_acc'], history['val_acc']
    loss, val_loss = history['train_loss'], history['val_loss']
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training Acc')
    plt.plot(epochs, val_acc, 'ro-', label='Validation Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend()
    plt.grid(True)
    plt.tight_layout(); plt.show()

plot_history(history)

def evaluate_model(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating on Test Set"):
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    test_acc = accuracy_score(all_labels, all_preds)
    print(f"✅ Final Test Accuracy: {test_acc:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix'); plt.ylabel('True Label'); plt.xlabel('Predicted Label')
    plt.show()

# Load the final model saved from the training run
final_model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES, drop_rate=0.4)
final_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
final_model = final_model.to(device)
evaluate_model(final_model, dataloaders['test'])
print("-" * 60)

def plot_confusion_matrix(dataloader, title="Confusion Matrix"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

# 🔹 Training set confusion matrix
plot_confusion_matrix(dataloaders['train'], title="Training Set Confusion Matrix")
print("✅ Training and Evaluation complete!")


# ==============================================================
# STEP 1: Mount Google Drive
# ==============================================================
from google.colab import drive
drive.mount('/content/drive')

import os

# Base dataset path
BASE_PATH = "/content/drive/MyDrive/Smart_Lung_Cancer_Project/dataset/raw
print("Available folders inside raw/:")
print(os.listdir(BASE_PATH))

# ==============================================================
# STEP 2: Update DATA_DIR 
# ==============================================================
DATA_DIR = os.path.join(BASE_PATH, "lung_cancer_image_set")  
print("Using dataset path:", DATA_DIR)

# ==============================================================
# STEP 3: Setup Dataloaders
# ==============================================================
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# Load datasets (train/val/test split)
full_dataset_with_aug = datasets.ImageFolder(DATA_DIR, transform=data_transforms['train'])
full_dataset_no_aug = datasets.ImageFolder(DATA_DIR, transform=data_transforms['val'])

total_size = len(full_dataset_with_aug)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

generator = torch.Generator().manual_seed(42)
train_indices, val_indices, test_indices = torch.utils.data.random_split(
    range(total_size), [train_size, val_size, test_size], generator=generator
)

train_dataset = Subset(full_dataset_with_aug, train_indices)
val_dataset = Subset(full_dataset_no_aug, val_indices)
test_dataset = Subset(full_dataset_no_aug, test_indices)

dataloaders = {
    'train': DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0),
    'val': DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0),
    'test': DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
}

class_names = full_dataset_with_aug.classes
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("✅ Datasets and dataloaders ready")
print(f"Classes: {class_names}")

# ==============================================================
# STEP 4: Reload Trained Model
# ==============================================================
import timm

MODEL_NAME = 'vit_base_patch16_224'
NUM_CLASSES = 3
MODEL_SAVE_PATH = "/content/drive/MyDrive/Smart_Lung_Cancer_Project/trained_models/ViT_Final_Report_Model.pth"

model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES, drop_rate=0.4)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
model = model.to(device)
model.eval()

print("✅ Trained model reloaded successfully")
