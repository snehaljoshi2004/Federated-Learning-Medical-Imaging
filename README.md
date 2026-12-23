# Federated Learning for Diabetic Retinopathy Classification

Diabetic retinopathy is a leading cause of preventable blindness, and finding it early depends on retinal images. Those images are spread across hospitals, and privacy laws such as GDPR and HIPAA restrict sharing them. This project explores training a classifier **across several simulated hospitals without pooling their images**, using **differential privacy** to limit what the shared model updates can reveal about any one patient. A Flask web app grades a retinal image and shows a **Grad-CAM heatmap** of the regions behind the prediction.

B.Tech project (semester VII) at IITRAM Ahmedabad by **Snehal Joshi and Anjali Singh**, supervised by Dr. Prasun Chandra Tripathi.

- **Snehal Joshi:** all YOLO model training
- **Anjali Singh:** most of the frontend

**Built on Dopamine.** The federated training code in `private_training/src/` comes from [ipc-lab/private-ml-for-health](https://github.com/ipc-lab/private-ml-for-health), the code of *Dopamine: Differentially Private Federated Learning on Medical Data* (Malekzadeh et al.), used under the MIT License, Copyright (c) 2020 ipc-lab. The web app also starts from that repository and uses its published SqueezeNet weights. In this repository we added:

- Grad-CAM heatmaps and a new interface for the web app
- a reworked MPI version of the federated training loop (`src_secure_aggregation/`)
- a YOLOv8 classification experiment on MNIST (`yolo.py`)

## How it works

```
APTOS 2019 retinal images
  → split evenly across simulated hospitals
  → each hospital trains locally with DP-SGD (Opacus):
        per-sample gradient clipping + Gaussian noise
  → model weights go to the server, never the images
  → server averages them (Federated Averaging)
  → new global model sent back for the next round
```

## Features

- **Federated learning** with Federated Averaging, over a configurable number of simulated hospitals and rounds
- **Differential privacy** with DP-SGD from Opacus, switched on with `--withDP 1`: each example's gradient is clipped, Gaussian noise is added, and the privacy spent (ε for a chosen δ) is tracked during training
- **Several training variants** for comparing privacy settings (see Project Structure)
- **Web app** (Flask): upload a retinal image, get one of 5 severity grades, and see a Grad-CAM heatmap

## Results

Results as given in our project report, on the APTOS 2019 dataset (2,931 training and 731 test images, 10 simulated hospitals). The proposed model is a YOLOv9 network adapted for classification, compared with four baseline setups:

| Metric (%) | Fed_1 | Fed_2 | Fed_3 | Fed_4 | Proposed (YOLOv9) |
|---|---|---|---|---|---|
| Precision | 78.50 | 80.20 | 82.70 | 85.10 | **91.20** |
| Recall | 79.10 | 80.80 | 83.30 | 85.90 | **92.50** |
| F1 score | 78.80 | 80.50 | 83.00 | 85.50 | **91.80** |
| Accuracy | 86.72 | 87.23 | 89.68 | 90.56 | **92.95** |

The baselines, as described in the report:

- **Fed_1:** federated learning without privacy protection
- **Fed_2:** federated learning with differential privacy
- **Fed_3:** differential privacy plus secure aggregation
- **Fed_4:** as Fed_3, with a stronger backbone and tuned training

Precision, recall and F1 are macro averages over the five grades. The YOLOv9 model and the logs behind this table are not part of this repository, so the code here does not reproduce these figures. The training scripts and web app here use SqueezeNet and ResNet-50.

## Dataset

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) (Kaggle): 3,662 labelled retinal fundus photographs in 5 grades: No DR, Mild, Moderate, Severe and Proliferative DR.

## Installation

Needs Python 3.8 or newer; an NVIDIA GPU is recommended for training.

```bash
git clone https://github.com/snehaljoshi2004/Federated-Learning-Medical-Imaging.git
cd Federated-Learning-Medical-Imaging
pip install torch torchvision "opacus<1.0" torchsummary flask opencv-python pillow numpy pandas matplotlib gdown
```

The training code uses Opacus's API from before version 1.0.

## Usage

### Train

Federated training with differential privacy, for example 10 hospitals and 50 rounds:

```bash
cd private_training/src
python federated_main_s3.py --dataset dr --num_users 10 --epochs 50 --local_ep 1 \
    --withDP 1 --max_grad_norm 1.0 --noise_multiplier 1.0 --delta 1e-5 --gpu cuda:0
```

Leave out `--gpu` to train on the CPU, and `--withDP 1` to train without differential privacy. All options are in `options.py`.

### Run the web app

```bash
cd App
python app.py
```

Then open http://localhost:5000, upload a retinal image (JPEG or PNG) and click **Get Diagnosis**. The model weights are downloaded for each prediction, so it needs internet. The result is a demonstration, not a diagnosis: always consult an eye specialist.

## Application Preview

Screens from the project report. The current app has a simpler layout and adds the Grad-CAM heatmap.

<img src="Image/app_preview.jpeg" width="700"/>

<img src="Image/result_preview.jpeg" width="500"/>

## Project Structure

```
Federated-Learning-Medical-Imaging/
├── private_training/
│   ├── src/                           training code from Dopamine
│   │   ├── baseline_main.py           centralized training (MNIST, Fashion-MNIST, CIFAR-100)
│   │   ├── federated_main_s1.py       one privacy engine per hospital (MNIST-style data for now)
│   │   ├── federated_main_s2.py       ResNet-50, tested after every local epoch
│   │   ├── federated_main_s3.py       SqueezeNet, privacy steps carried between rounds
│   │   ├── federated_main_s4.py       SqueezeNet, noise shared across hospitals
│   │   ├── update_s1..s4.py           local training at each hospital
│   │   ├── datasets.py, sampling.py   data loading and split across hospitals
│   │   ├── logging_results.py         accuracy and privacy (ε) logs
│   │   └── yolo.py                    YOLOv8 classification experiment on MNIST
│   └── src_secure_aggregation/        MPI version for MNIST-style data (plain averaging)
└── App/
    ├── app.py                         Flask routes
    ├── inference.py                   prediction and Grad-CAM
    ├── commons.py                     model loading and image preprocessing
    └── templates/, static/            web pages
```

## Limitations

- The hospitals are simulated on one machine, with images split evenly and at random. Real hospital data would be less uniform.
- Encrypted (secure) aggregation is not implemented in this repository: the server sees each hospital's weights. Scenario 4 splits its noise on the assumption that they are hidden, so its reported ε does not hold against the server.
- The web app has not been clinically validated.

## References

- M. Malekzadeh, B. Hasircioglu, N. Mital, K. Katarya, M. E. Ozfatura and D. Gündüz, *Dopamine: Differentially Private Federated Learning on Medical Data*, PPAI-21, 2021. [Paper](https://arxiv.org/abs/2101.11693), [code](https://github.com/ipc-lab/private-ml-for-health)
- Q. Yang, Y. Liu, T. Chen and Y. Tong, *Federated Machine Learning: Concept and Applications*, arXiv:1902.04885.
- T. Yang, X. Yu, M. J. McKeown and Z. J. Wang, *When Federated Learning Meets Medical Image Analysis: A Systematic Review with Challenges and Solutions*, Frontiers in Medicine.
