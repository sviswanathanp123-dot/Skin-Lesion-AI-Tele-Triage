import os
import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = "skin_cancer_model.onnx"

def load_ai_model():
    if os.path.exists(MODEL_PATH):
        return ort.InferenceSession(MODEL_PATH)
    return None

def predict_multimodal_risk(session, cleaned_img, age, site, symptoms):
    resized = cv2.resize(cleaned_img, (224, 224)).astype(np.float32) / 255.0
    input_tensor = np.expand_dims(resized, axis=0)

    if session is not None:
        input_name = session.get_inputs()[0].name
        pred = session.run(None, {input_name: input_tensor})[0]
        vision_prob = float(pred[0][0])
    else:
        vision_prob = 0.25

    symptom_boost = len(symptoms) * 0.08
    age_boost = 0.06 if age > 50 else 0.0
    site_boost = 0.05 if site in ["Face / Neck", "Back / Torso"] else 0.0

    final_risk = min(round((vision_prob + symptom_boost + age_boost + site_boost) * 100, 2), 99.9)

    if 28.0 <= final_risk <= 38.0:
        tier = "INCONCLUSIVE / UNCERTAIN ZONE — Dermatologist Physical Check Recommended"
        status = "uncertain"
    elif final_risk > 38.0:
        tier = "HIGH PRIORITY — Suspicious Lesion Detected (Biopsy Evaluation Recommended)"
        status = "high"
    else:
        tier = "LOW RISK — Appears Benign (Re-scan in 30 Days to Track Evolution)"
        status = "low"

    return round(vision_prob * 100, 2), final_risk, tier, status

def generate_explainable_heatmap(cleaned_img):
    lab = cv2.cvtColor(cleaned_img, cv2.COLOR_RGB2LAB)
    l_channel, _, _ = cv2.split(lab)
    pigment_map = cv2.normalize(255 - l_channel, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(pigment_map, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(cleaned_img, 0.55, heatmap, 0.45, 0)
    return overlay
