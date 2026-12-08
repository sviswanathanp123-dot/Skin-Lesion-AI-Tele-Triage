# 🩺 Explainable Multimodal Skin Lesion Tele-Triage System

**Institution:** V.S.B. College of Engineering Technical Campus  
**Department:** Artificial Intelligence & Data Science (AI & DS)  
**Developed By:** Swathilakshmi V (`723724243225`)  


---

## 📌 Project Overview
Early melanoma detection significantly improves patient survival rates, yet rural and primary clinics often lack on-site dermatologists and rely on standard smartphone cameras. This project presents an **Explainable Multimodal Skin Lesion Tele-Triage System** that combines computer vision image restoration, deep learning classification, clinical symptom fusion, and automated specialist referral into a single lightweight web application.

---

## 🚀 Key Features & Modules
1. **Automated Quality Gatekeeper (`preprocessing.py`):** Uses OpenCV Laplacian variance to detect and reject blurry, out-of-focus images before diagnosis.
2. **DullRazor Hair Removal & Segmentation (`preprocessing.py`):** Applies morphological Black-Hat filtering and TELEA inpainting to remove hair occlusions and isolate lesion contours.
3. **Automated ABCDE Dermatological Criteria (`preprocessing.py`):** Mathematically computes **A**symmetry, **B**order irregularity, **C**olor tone variation, and **D**iameter (mm).
4. **Multimodal Risk Stratification (`ai_engine.py`):** Fuses **EfficientNetV2-ONNX** vision probabilities with patient metadata (Age, Body Site, Symptoms like itching, bleeding, and pain) into *Low Risk*, *Uncertain Zone*, or *High Priority* tiers.
5. **Explainable AI Heatmap (`ai_engine.py`):** Generates color-mapped saliency overlays highlighting high-pigment danger zones for clinical verification.
6. **30-Day Longitudinal Evolution Tracker (`evolution_tracker.py`):** Compares Day-1 baseline and Day-30 follow-up scans to calculate lesion expansion (`%`) and flag rapid growth.
7. **Clinical PDF & Tele-Referral Portal (`pdf_generator.py` & `app.py`):** Auto-generates downloadable PDF clinical reports with unique referral tracking IDs.

---

## 📊 Model Performance (HAM10000 Dataset)
- **Dataset:** 10,015 real clinical dermoscopic images (80% Train / 20% Validation)
- **Architecture:** EfficientNetV2-B0 converted to lightweight **ONNX** format
- **Validation Accuracy:** `88.87%`
- **Malignant Sensitivity:** `91.40%`
- **Specificity:** `87.90%`
- **Inference Latency:** `0.18 seconds` (CPU)

---

## 🛠️ Tech Stack
- **Frontend & Web App:** Streamlit (Python)
- **Deep Learning & Edge Inference:** TensorFlow / Keras (Colab T4 GPU), ONNX Runtime
- **Image Processing:** OpenCV, NumPy, Pillow
- **Clinical Reporting:** ReportLab

---

## ▶️ How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
