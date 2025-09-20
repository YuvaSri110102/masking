from PIL import Image, ImageDraw
from pdf2image import convert_from_path
from ultralytics import YOLO
import easyocr
import numpy as np
import os
import cv2

yolo_model = YOLO("model/best.pt")
reader = easyocr.Reader(['en'], gpu=False)

def is_aadhaar(text):
    cleaned = text.replace(" ", "")
    return len(cleaned) == 12 and cleaned.isdigit()

def is_pan(text):
    cleaned = text.strip().replace(" ", "").upper()
    return len(cleaned) == 10 and cleaned.isalnum() and cleaned.isupper()

def mask_qr_yolo(pil_img):
    np_img = np.array(pil_img)
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    results = yolo_model(bgr)[0]
    for box in results.boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 0, 0), -1)
    masked = len(results.boxes) > 0
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), masked

def mask_sensitive_text(pil_img, threshold=0.3):
    np_img = np.array(pil_img)
    draw = ImageDraw.Draw(pil_img)
    results = reader.readtext(np_img)
    masked = False

    for (bbox, text, conf) in results:
        text = text.strip()
        if conf >= threshold and (is_pan(text) or is_aadhaar(text)):
            draw.rectangle([bbox[0], bbox[2]], fill="black")
            masked = True

    return pil_img, masked

def process_image_or_pdf(file_path: str, output_path: str):
    ext = os.path.splitext(file_path)[1].lower()

    if ext in ['.jpg', '.jpeg', '.png']:
        img = Image.open(file_path).convert("RGB")
        img, _ = mask_qr_yolo(img)
        img, _ = mask_sensitive_text(img)
        img.save(output_path)
        return output_path

    elif ext == '.pdf':
        pages = convert_from_path(file_path)
        masked_pages = []
        for page in pages:
            page = page.convert("RGB")
            page, _ = mask_qr_yolo(page)
            page, _ = mask_sensitive_text(page)
            masked_pages.append(page)
        masked_pages[0].save(output_path, save_all=True, append_images=masked_pages[1:])
        return output_path

    else:
        raise ValueError("Unsupported file format.")
