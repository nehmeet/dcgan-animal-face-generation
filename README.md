# 🐶 DCGAN – Animal Face Generation (PyTorch)

This repository implements a **Deep Convolutional Generative Adversarial Network (DCGAN)** using **PyTorch** to generate **128×128 RGB animal face images**.  
The model is trained on the **AFHQ (Animal Faces HQ)** dataset and can generate realistic images of cats, dogs, and wild animals.

---

## 📌 Features

- DCGAN implemented **from scratch**
- Generates **128×128** high-resolution images
- Uses **label smoothing** and **noise injection** for stable training
- Supports **saving and resuming training**
- Optimized for **Kaggle GPU environments**
- Progressive visualization of generated samples

---

## 📂 Dataset

**AFHQ – Animal Faces Dataset**

- Kaggle link:  
  https://www.kaggle.com/datasets/andrewmvd/animal-faces
- Used split:
- Images are resized to 128×128 and normalized to `[-1, 1]`.

---

## 🧠 Model Architecture

### Generator
- Input: 100-dimensional latent vector
- Transposed Convolutions + BatchNorm + ReLU
- Output: 128×128 RGB image
- Activation: `Tanh`

### Discriminator
- Convolutions + BatchNorm + LeakyReLU
- Output: Real/Fake probability
- Activation: `Sigmoid`

---

## ⚙️ Training Configuration

| Parameter | Value |
|--------|------|
| Image Size | 128×128 |
| Latent Dimension | 100 |
| Batch Size | 128 |
| Epochs | 128 |
| Generator LR | 0.0001 |
| Discriminator LR | 0.00004 |
| Optimizer | Adam |
| Beta1 | 0.5 |
| Loss Function | Binary Cross Entropy |

Additional techniques:
- Label smoothing for real images
- Gaussian noise added to discriminator inputs

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install torch torchvision matplotlib pillow
