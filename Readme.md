<p align="center">
  <img src="https://img.icons8.com/fluency/96/satellite.png" width="80"/>
</p>

<p align="center">
  <strong>AI-powered satellite image analysis for environmental monitoring</strong><br>
  Detecting land degradation using deep learning and remote sensing
</p>

---

## 🌍 Overview

An intelligent web-based system that analyzes satellite imagery to identify land degradation and environmental conditions using **Convolutional Neural Networks (CNNs)**.

The application is designed to assist in **environmental monitoring and desertification detection**, with a specific focus on ecologically sensitive regions such as the **Aravalli range**.

---

## ✨ Highlights

- 🛰️ **Satellite Image Understanding**
- 🧠 **Custom-Trained CNN Model**
- 📊 **Confidence-Based Predictions**
- 🎨 **Modern Dark-Themed UI**
- ⚡ **Fast & Lightweight Inference**

---

## 🔍 What the Model Detects

| Category                  | Description                        |
| ------------------------- | ---------------------------------- |
| 🌿 Green Area             | Healthy vegetation or forest cover |
| 🏜️ Desert / Degraded Land | Barren or desertified regions      |
| 💧 Water Bodies           | Rivers, lakes, or reservoirs       |
| ☁️ Cloud Cover            | Cloud-obstructed satellite imagery |

---

## 🧠 Deep Learning Approach

- Image normalization and resizing
- Feature extraction using **Convolutional layers**
- Spatial reduction with **Max-Pooling**
- Classification via **Fully Connected Dense layers**
- Softmax-based multi-class output

The trained model is exported as a reusable `.h5` file for deployment.

---

## 🎨 User Interface

- Clean **dark mode** design
- Card-based layout for results
- Sidebar project summary
- Real-time progress and confidence display
- Fully responsive Streamlit components

---

## 🛠️ Technology Stack

<p align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-blue?logo=numpy)

</p>

---

## 🧪 Model Training Pipeline

1. Dataset loading via directory-based structure
2. Automatic image rescaling and validation split
3. CNN architecture design and compilation
4. Training with categorical cross-entropy loss
5. Model serialization for inference use

---

## ▶️ Run the Application

```bash
# Install required packages
pip install streamlit tensorflow numpy pillow

# Launch the web app
streamlit run app.py
```
