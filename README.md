# Privacy-Preserving Federated Learning for Diabetic Retinopathy

Diabetic retinopathy is a leading cause of preventable blindness, and finding it early depends on retinal images. Hospitals can't simply pool those images, because privacy laws such as GDPR and HIPAA forbid sharing patient data. This project trains a diabetic retinopathy classifier **across several simulated hospitals without any of them sharing a single image**, and adds **differential privacy** so that the shared model updates can't reveal individual patients either. A Flask web app then grades new retinal images and shows **Grad-CAM heatmaps** of the regions behind each prediction.

B.Tech project (semester VII) at IITRAM Ahmedabad by **Snehal Joshi and Anjali Singh**, supervised by Dr. Prasun Chandra Tripathi. The federated training scenarios follow the comparison framework of *Dopamine: Differentially Private Federated Learning on Medical Data* (Malekzadeh et al.).

## How it works

```
APTOS 2019 retinal images
  → split across simulated hospitals (each keeps its own images)
  → each hospital trains locally with DP-SGD (Opacus):
        per-sample gradient clipping + Gaussian noise
  → only the noisy model updates go to the server
  → server combines them with Federated Averaging (FedAvg)
  → new global model sent back for the next round
  → final model served by the Flask app with Grad-CAM
```

## Features

- **Federated learning** with Federated Averaging over a configurable number of simulated hospitals and training rounds
- **Differential privacy** with DP-SGD from Opacus: each example's gradient is clipped to a maximum norm, Gaussian noise is added, and the privacy spent (ε for a chosen δ) is tracked during training
- **Four federated scenarios** (`federated_main_s1.py` to `federated_main_s4.py`) and a **centralized baseline** (`baseline_main.py`), to compare how much accuracy each level of privacy costs
- **Encrypted aggregation** (`src_secure_aggregation/`): a variant where hospitals encrypt their updates with homomorphic encryption, so the server only ever sees their sum
- **Web app** (Flask): upload a retinal image, get one of 5 severity grades, and see a Grad-CAM heatmap of the areas that drove the prediction
- Models: ResNet-50 and SqueezeNet 1.1 (pretrained on ImageNet, 5-class output)

## Dataset

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) (Kaggle): 3,662 labelled retinal fundus photographs in 5 grades: No DR, Mild, Moderate, Severe and Proliferative DR.

## Installation

Needs Python 3.8 or newer; an NVIDIA GPU is recommended for training.

```bash
git clone https://github.com/snehaljoshi2004/Federated-Learning-Medical-Imaging.git
cd Federated-Learning-Medical-Imaging
pip install torch torchvision "opacus<1.0" torchsummary flask opencv-python pillow numpy pandas gdown
```

The training code uses Opacus's API from before version 1.0.

## Usage

### Train

```bash
cd private_training/src

# Centralized baseline
python baseline_main.py --dataset dr --gpu 0

# Federated learning with differential privacy, e.g. 10 hospitals, 50 rounds
python federated_main_s2.py --dataset dr --num_users 10 --epochs 50 --withDP 1 \
    --max_grad_norm 1.0 --noise_multiplier 1.0 --delta 1e-5 --gpu 0
```

All options are in `private_training/src/options.py`.

### Run the web app

```bash
cd App
python app.py
```

Then open http://localhost:5000, upload a retinal image (JPEG or PNG) and click **Analyze Scan**. The result is an aid for screening, not a diagnosis: always confirm with an eye specialist.

## Application Preview

<img src="Image/app_preview.jpeg" width="700"/>

<img src="Image/result_preview.jpeg" width="700"/>

## Project Structure

```
Federated-Learning-Medical-Imaging/
├── private_training/
│   ├── src/
│   │   ├── baseline_main.py           centralized training
│   │   ├── federated_main_s1..s4.py   four federated scenarios
│   │   ├── update_s1..s4.py           local training at each hospital (DP-SGD)
│   │   ├── datasets.py, sampling.py   APTOS loading and split across hospitals
│   │   ├── models.py, options.py, utils.py
│   │   └── logging_results.py         accuracy and privacy (ε) per round
│   └── src_secure_aggregation/        encrypted aggregation variant
└── App/
    ├── app.py                         Flask routes
    ├── inference.py                   prediction and Grad-CAM
    ├── commons.py                     model loading and image preprocessing
    └── templates/, static/            web pages
```

## References

- M. Malekzadeh et al., *Dopamine: Differentially Private Federated Learning on Medical Data*, Imperial College London.
- Q. Yang, Y. Liu, T. Chen and Y. Tong, *Federated Machine Learning: Concept and Applications*, arXiv:1902.04885.
- T. Yang, X. Yu, M. J. McKeown and Z. J. Wang, *When Federated Learning Meets Medical Image Analysis: A Systematic Review with Challenges and Solutions*, Frontiers in Medicine.
