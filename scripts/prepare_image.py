import os
import cv2
import json
from sklearn.model_selection import train_test_split

raw_dir = "data/raw"
out_dir = "data/processed_images"
IMG_SIZE = (128, 128)  # Sabhi images same size ki hongi

classes = sorted([d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))])
label_map = {sign: idx for idx, sign in enumerate(classes)}

os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=2)

for sign in classes:
    src_folder = os.path.join(raw_dir, sign)
    files = [f for f in os.listdir(src_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    train_files, temp_files = train_test_split(files, test_size=0.30, random_state=42)
    val_files, test_files = train_test_split(temp_files, test_size=0.50, random_state=42)

    for split_name, split_files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        dest_folder = os.path.join(out_dir, split_name, sign)
        os.makedirs(dest_folder, exist_ok=True)

        for file in split_files:
            img = cv2.imread(os.path.join(src_folder, file))
            if img is not None:
                resized = cv2.resize(img, IMG_SIZE)
                cv2.imwrite(os.path.join(dest_folder, file), resized)

    print(f"Images ready for sign: {sign}")

print("\nDone! Image dataset saved in data/processed_images/")