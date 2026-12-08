import cv2
import numpy as np

def check_blur(image_np, threshold=70.0):
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score >= threshold, round(score, 2)

def remove_hair(image_np):
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)
    cleaned = cv2.inpaint(image_np, thresh, 2, cv2.INPAINT_TELEA)
    return cleaned

def segment_and_abcde(cleaned_img):
    h, w, _ = cleaned_img.shape
    gray = cv2.cvtColor(cleaned_img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segmented = cleaned_img.copy()
    pixel_area = 0
    valid_contours = []

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if x > 5 and y > 5 and (x + cw) < (w - 5) and (y + ch) < (h - 5) and area > 30:
            valid_contours.append(c)

    abcde = {"A_Asymmetry": "Low", "B_Border": "Regular", "C_Color_Shades": 1, "D_Diameter_mm": 2.5}

    if valid_contours:
        largest = max(valid_contours, key=cv2.contourArea)
        pixel_area = int(cv2.contourArea(largest))
        perimeter = cv2.arcLength(largest, True)
        cv2.drawContours(segmented, [largest], -1, (0, 255, 0), 2)

        x, y, cw, ch = cv2.boundingRect(largest)
        aspect_ratio = max(cw, ch) / (min(cw, ch) + 1e-5)
        abcde["A_Asymmetry"] = "High (Asymmetric)" if aspect_ratio > 1.35 else "Low (Symmetric)"

        compactness = (perimeter ** 2) / (4 * np.pi * (pixel_area + 1e-5))
        abcde["B_Border"] = "Irregular / Jagged" if compactness > 1.65 else "Smooth / Regular"

        lesion_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(lesion_mask, [largest], -1, 255, -1)
        std_colors = np.std(cleaned_img[lesion_mask == 255], axis=0)
        color_var = np.mean(std_colors)
        abcde["C_Color_Shades"] = 3 if color_var > 35 else (2 if color_var > 20 else 1)

        equiv_diameter_px = np.sqrt(4 * pixel_area / np.pi)
        abcde["D_Diameter_mm"] = round(equiv_diameter_px * 0.045, 2)

    return segmented, pixel_area, abcde
