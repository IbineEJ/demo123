import os
import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Paths
image_folder = "dataset/images/train"
label_folder = "dataset/labels/train"

# Create label folder if not exists
os.makedirs(label_folder, exist_ok=True)

for img_name in os.listdir(image_folder):

    if not img_name.endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(image_folder, img_name)

    print(f"Processing: {img_name}")

    img = cv2.imread(img_path)

    if img is None:
        print("❌ Image not read:", img_name)
        continue

    h, w, _ = img.shape

    results = model(img)

    txt_path = os.path.join(label_folder, img_name.replace(".png", ".txt"))

    with open(txt_path, "w") as f:
        for r in results:

            if len(r.boxes) == 0:
                print("⚠️ No detection:", img_name)

            for box in r.boxes.xyxy:
                x1, y1, x2, y2 = box.tolist()

                # Convert to YOLO format
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                f.write(f"0 {cx} {cy} {bw} {bh}\n")

print("✅ Label generation DONE")

print("Finally done")