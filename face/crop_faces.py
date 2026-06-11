"""
Crop faces from photobooth captures using bounding box metadata.
Run: python crop_faces.py
"""

import cv2
import json
import os
from pathlib import Path

# Input/output directories
CAPTURES_DIR = "captures"
CROPS_DIR = "crops"

os.makedirs(CROPS_DIR, exist_ok=True)


def main():
    for json_file in sorted(Path(CAPTURES_DIR).glob("*.json")):
        with open(json_file) as f:
            data = json.load(f)
        
        img_path = data["image_path"]
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {img_path}")
            continue
        
        base_name = json_file.stem
        
        for i, face in enumerate(data["faces"]):
            x1, y1, x2, y2 = map(int, face["bbox"])
            crop = img[y1:y2, x1:x2]
            
            # Ensure crop is valid
            if crop.size == 0:
                print(f"Warning: Empty crop for face {i} in {base_name}")
                continue
            
            output_path = Path(CROPS_DIR) / f"{base_name}_face{i}.jpg"
            cv2.imwrite(str(output_path), crop)
            print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
