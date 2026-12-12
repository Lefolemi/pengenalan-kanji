import os
import cv2
import numpy as np
import shutil

RAW_DIR = "dataset/raw"
AUG_DIR = "dataset/augmented"
os.makedirs(AUG_DIR, exist_ok=True)

def imread_unicode(path):
    """Safely reads images with Japanese/Unicode filenames on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

def imwrite_unicode(path, img):
    """Safely writes images with Japanese/Unicode filenames on Windows."""
    ext = os.path.splitext(path)[1]
    success, encoded = cv2.imencode(ext, img)
    if success:
        encoded.tofile(path)

def augment_image(img):
    augmented = []
    h, w = img.shape

    # 1. Slight Rotations (-8 and +8 degrees)
    for angle in [-8, 8]:
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        rot = cv2.warpAffine(img, M, (w, h), borderValue=255)
        augmented.append(rot)

    # 2. Thicker strokes (Erosion on black-on-white image)
    kernel = np.ones((2, 2), np.uint8)
    thick = cv2.erode(img, kernel, iterations=1)
    augmented.append(thick)

    # 3. Thinner strokes (Dilation on black-on-white image)
    thin = cv2.dilate(img, kernel, iterations=1)
    augmented.append(thin)

    # 4. Slight scale down (simulates smaller writing in frame)
    M_scale = cv2.getRotationMatrix2D((w // 2, h // 2), 0, 0.85)
    scaled = cv2.warpAffine(img, M_scale, (w, h), borderValue=255)
    augmented.append(scaled)

    return augmented

def run_augmentation():
    files = [f for f in os.listdir(RAW_DIR) if f.endswith(".png")]
    print(f"Found {len(files)} base images. Augmenting...")

    for filename in files:
        src_path = os.path.join(RAW_DIR, filename)
        shutil.copy(src_path, os.path.join(AUG_DIR, filename))

        kanji_char = filename.split("_")[0]
        img = imread_unicode(src_path)

        if img is None:
            print(f"Warning: Skipping unreadable file {filename}")
            continue

        aug_images = augment_image(img)
        for idx, aug_img in enumerate(aug_images, start=2):
            new_name = f"{kanji_char}_{idx:03d}.png"
            imwrite_unicode(os.path.join(AUG_DIR, new_name), aug_img)

    print(f"Done! Total images in {AUG_DIR}: {len(os.listdir(AUG_DIR))}")

if __name__ == "__main__":
    run_augmentation()