
# Private Diabetic Retinopathy Diagnosis System
A privacy-first web application for diabetic retinopathy diagnosis using machine learning.  
This application performs medical image analysis locally on the user's device, ensuring patient data privacy.

The system also implements a **federated learning framework** for classifying diabetic retinopathy stages from retinal fundus images. Instead of centralizing sensitive medical data, YOLO models are trained locally across multiple simulated hospitals, and model updates are aggregated securely.

---

## Features

- **Privacy-First Architecture**: All image processing happens locally on the client side
- **Image Upload Support**: JPEG, JPG, and PNG retinal scan images
- **Federated Learning for Diabetic Retinopathy Classification**
- **Comparative Analysis** with centralized training approaches

---

## Technology Stack

- **Frontend**: HTML5, CSS, JavaScript
- **Backend**: Flask
- **Framework**: PyTorch
- **Federated Learning**: PySyft

---

## Dataset

### APTOS 2019 Blindness Detection Dataset

- Dataset used for diabetic retinopathy severity classification
- Contains labeled retinal fundus images

Link:  
https://www.kaggle.com/competitions/aptos2019-blindness-detection/data

---

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/anjSingh453/Federated-Learning-/tree/main
   
2. Install required Python packages:
   ```bash
   pip install -r requirements.txt
   

3. Run the application:
   ```bash
   python app.py
      

4. Open your browser and navigate to:
   ```bash
      http://localhost:5000

---

## Usage

- **Upload Scan**: Click on the upload area or *"Click to select retinal scan image"* button
- **Select Image**: Choose a JPEG, JPG, or PNG file from your device
- **Analyze**: Click the *"Analyze Scan"* button
- **View Results**: The diagnosis will be displayed on a new page
- **Consult Professional**: Always follow up with a qualified healthcare provider

---

## Supported Image Formats

- JPEG (`.jpg`, `.jpeg`)
- PNG (`.png`)

> **Note:** Only retinal scan images should be uploaded for accurate diagnosis.

---

## Privacy & Security

This application follows privacy-first principles:

- No data is sent to external servers
- All processing occurs locally on your device
- Images are not stored after analysis
- No user tracking or analytics

## Application Preview

<img src="Image/app_preview.jpeg" width="700"/>

<img src="Image/result_preview.jpeg" width="700"/>

   
