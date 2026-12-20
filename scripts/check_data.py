import os
import cv2

data_dir = "data/raw"
total = 0
broken = 0

for sign in sorted(os.listdir(data_dir)):
    sign_path = os.path.join(data_dir, sign)
    if not os.path.isdir(sign_path):
        continue
    valid = 0
    for f in os.listdir(sign_path):
        img = cv2.imread(os.path.join(sign_path, f))
        if img is None:
            broken += 1
        else:
            valid += 1
    total += valid
    print(f"Sign '{sign}': {valid} images")

print(f"\nTotal valid images: {total} | Broken images: {broken}")