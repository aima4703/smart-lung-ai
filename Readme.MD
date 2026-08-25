# SmartLung AI

An AI-powered web application for classifying lung cancer from histopathological images, built as a BSc Computing final year project at Arden University.

## Overview

Lung cancer is one of the leading causes of cancer death worldwide, and early, accurate detection significantly improves treatment outcomes. SmartLung AI is a diagnostic support system that classifies histopathological lung tissue images into three categories:

- **Adenocarcinoma**
- **Squamous Cell Carcinoma**
- **Benign Tissue**

The core of the system is a **Vision Transformer (ViT)** model, trained on a public dataset of 15,000 histopathological images and benchmarked against four established CNN architectures (ResNet50, VGG19, DenseNet201, AlexNet). The ViT model achieved **99.96% test accuracy**, outperforming the best CNN baseline while running more than twice as fast.

To make predictions interpretable for clinicians, the system integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)**, which visually highlights the regions of an image that most influenced the model's decision. A t-SNE analysis of the learned feature space further confirms that the three classes form well-separated clusters, validating the quality of the learned representations.

## Features

- Web-based interface for uploading and classifying lung tissue images
- Vision Transformer (ViT) model for image classification
- Comparative CNN baselines: ResNet50, VGG19, DenseNet201, AlexNet
- Grad-CAM visual explanations for model predictions
- User accounts (registration, login, profile management)
- Classification history tracking
- Downloadable PDF diagnostic reports
- Clinical guidelines reference page

## Tech Stack

**Backend:** Flask, SQLite, PyTorch, timm, OpenCV, Pillow
**Frontend:** HTML, CSS, JavaScript, Bootstrap
**ML/Training:** PyTorch, torchvision, scikit-learn, matplotlib, seaborn
**Other:** pdfkit (PDF report generation), pyngrok (public tunneling for demo/dev)

## Project Structure

```
smart-lung-ai/
├── app.py                       # Flask application (routes, auth, inference, PDF reports)
├── requirements.txt
├── templates/                   # HTML templates
│   ├── layout.html
│   ├── login.html
│   ├── register.html
│   ├── home.html
│   ├── demo.html
│   ├── upload.html
│   ├── history.html
│   ├── guidelines.html
│   ├── profile.html
│   └── report_template.html
├── static/
│   ├── css/style.css
│   └── js/script.js
├── notebooks/                   # Model training and evaluation
│   ├── train_resnet50.py
│   ├── train_vgg19.py
│   ├── train_densenet201.py
│   ├── train_alexnet.py
│   ├── eval_resnet50.py
│   ├── eval_vgg19.py
│   ├── eval_densenet201.py
│   ├── vit_model.py             # ViT training, evaluation and t-SNE analysis
│   └── gradcam_analysis.py      # Grad-CAM explainability
└── tests/
    └── testing.py
```

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/aima4703/smart-lung-ai.git
cd smart-lung-ai
pip install -r requirements.txt
```

### Configuration

The app uses an ngrok auth token for public tunneling during development. Set it as an environment variable rather than hardcoding it:

```bash
# Windows (PowerShell)
$env:NGROK_AUTHTOKEN="your_token_here"

# macOS/Linux
export NGROK_AUTHTOKEN="your_token_here"
```

### Running the app

```bash
python app.py
```

The app will start locally on port 5000. If an ngrok auth token is configured, a public URL will also be printed to the console.

## Model Training

The `notebooks/` directory contains the training and evaluation scripts for each architecture. These were originally developed and run in Google Colab (with Google Drive mounted for dataset/model storage), so file paths may need adjusting for local execution.

| Model | Role |
|---|---|
| ResNet50, VGG19, DenseNet201, AlexNet | CNN baselines for comparison |
| Vision Transformer (ViT) | Primary classification model |
| Grad-CAM | Post-hoc explainability for predictions |

## Results

- **ViT test accuracy:** 99.96%
- **Speed:** More than 2x faster inference than the best-performing CNN baseline
- **t-SNE analysis:** Confirms clear separation between the three diagnostic classes in the learned feature space

## Author

Awais Malik — BSc Computing, Arden University

## License

This project was developed for academic purposes as part of a final year dissertation.