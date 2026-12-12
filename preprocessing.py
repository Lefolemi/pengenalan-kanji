import cv2
import numpy as np
from PIL import Image

def preprocess_user_image(image_bytes: bytes, target_size=(128, 128)) -> Image.Image:
    # 1. Decode image bytes to OpenCV grayscale
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    # 2. Blur slightly to remove paper grain/camera noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 3. Adaptive Thresholding (handles uneven shadows across paper)
    # Produces black strokes (0) on white background (255)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, blockSize=21, C=10
    )

    # 4. Crop tightly around the Kanji strokes
    # Invert temporarily to find bounding box of non-zero (ink) pixels
    inverted = cv2.bitwise_not(thresh)
    coords = cv2.findNonZero(inverted)
    
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        # Add 15% padding around the character so strokes aren't touching edges
        pad_x = int(w * 0.15)
        pad_y = int(h * 0.15)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(thresh.shape[1], x + w + pad_x)
        y2 = min(thresh.shape[0], y + h + pad_y)
        cropped = thresh[y1:y2, x1:x2]
    else:
        cropped = thresh

    # 5. Resize while preserving aspect ratio onto a square white canvas
    h, w = cropped.shape
    scale = min((target_size[0] - 16) / w, (target_size[1] - 16) / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full(target_size, 255, dtype=np.uint8)
    x_offset = (target_size[0] - new_w) // 2
    y_offset = (target_size[1] - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    # Convert back to RGB PIL Image for PyTorch feature extractor
    return Image.fromarray(canvas).convert("RGB")