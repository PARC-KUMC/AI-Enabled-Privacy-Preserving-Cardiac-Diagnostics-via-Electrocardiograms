# AI-Enabled-Privacy-Preserving-Cardiac-Diagnostics-via-Electrocardiograms
We leverage a variational autoencoder (VAE) with a dual-discriminator architecture. One adversarial branch reduces soft biometric encoding, while the other preserves clinically important discrimination of reduced left ventricular ejection fraction (LVEF). The privacy-preserving reconstructed ECGs reduced identifiability of soft biometrics.

# 🫀 ECG Variational Autoencoder (VAE) with Adversarial Debiasing and LVEF Prediction

This project implements a **Variational Autoencoder (VAE)** for **ECG data** with **adversarial training** to remove gender bias and predict **Left Ventricular Ejection Fraction (LVEF)**.  
It combines **representation learning**, **privacy preservation**, and **clinical prediction** into one unified model.

---

### 🚀 Features
- VAE-based ECG feature learning  
- Adversarial debiasing for gender fairness  
- LVEF prediction from latent space  
- Wave-weighted reconstruction (P-wave, QRS, T-wave)  
- Orthogonal ECG transformation (8 leads → 3 signals)

---

### ⚙️ Requirements
```bash
pip install tensorflow numpy matplotlib
TensorFlow ≥ 2.10
Python ≥ 3.9
GPU (recommended)
