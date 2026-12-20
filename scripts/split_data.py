import os
import json
import shutil
from sklearn.model_selection import train_test_split

raw_dir = "data/raw"
out_dir = "data/processed"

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
            shutil.copy2(os.path.join(src_folder, file), os.path.join(dest_folder, file))

print("Done! Dataset split into data/processed/train, val, and test.")