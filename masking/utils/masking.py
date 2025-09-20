from PIL import Image, ImageDraw
from pdf2image import convert_from_path
import cv2, numpy as np, easyocr, os
from ultralytics import YOLO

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
    masked_aadhar, masked_pan = False, False

    for (bbox, text, conf) in results:
        text = text.replace(" ", "").strip()

        if conf >= threshold and is_aadhaar(text):
            (x1, y1) = bbox[0]
            (x2, y2) = bbox[2]
            full_width = x2 - x1
            first8_width = int(full_width * (2 / 3))
            draw.rectangle([x1, y1, x1 + first8_width, y2], fill="black")
            masked_aadhar = True

        elif conf >= threshold and is_pan(text):
            draw.rectangle([bbox[0], bbox[2]], fill="black")
            masked_pan = True

    return pil_img, masked_aadhar, masked_pan

def process_image_or_pdf(input_path, output_path, poppler_path=None):
    ext = os.path.splitext(input_path)[1].lower()
    details = {"aadhar_masked": False, "pan_masked": False, "qr_masked": False}

    if ext in ['.png', '.jpg', '.jpeg']:
        img = Image.open(input_path).convert("RGB")
        img, masked_qr = mask_qr_yolo(img)
        img, masked_aadhar, masked_pan = mask_sensitive_text(img)
        details["qr_masked"] = masked_qr
        details["aadhar_masked"] = masked_aadhar
        details["pan_masked"] = masked_pan
        img.save(output_path)

    elif ext == '.pdf':
        pages = convert_from_path(input_path, poppler_path=poppler_path)
        masked_pages = []
        for page in pages:
            page = page.convert("RGB")
            page, masked_qr = mask_qr_yolo(page)
            page, masked_aadhar, masked_pan = mask_sensitive_text(page)
            details["qr_masked"] = details["qr_masked"] or masked_qr
            details["aadhar_masked"] = details["aadhar_masked"] or masked_aadhar
            details["pan_masked"] = details["pan_masked"] or masked_pan
            masked_pages.append(page)
        masked_pages[0].save(output_path, save_all=True, append_images=masked_pages[1:])

    else:
        raise ValueError("Unsupported file format.")

    return any(details.values()), details
