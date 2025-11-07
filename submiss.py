from ultralytics import YOLO
from pathlib import Path
import json

MODEL_PATH = r"F:\N5K1\thi giac may tinh\fisheye\output_aicity2025_fast\fisheye_yolov8l_fast\weights\best.pt"
TEST_DIRS = [
    Path(r"F:\test_fisheye\images"),
    Path(r"F:\test_fisheye\images1")
]
OUT_JSON = Path(r"F:\test_fisheye\submission.json")

CLASS_NAMES = ["Bus", "Bike", "Car", "Pedestrian", "Truck"]
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
sceneList = ['M', 'A', 'E', 'N']

def get_image_id(img_name: str) -> int:
    if img_name.lower().endswith(".png"):
        img_name = img_name[:-4]
    parts = img_name.split('_')  # ví dụ: ["camera1", "A", "12"]
    if len(parts) < 3:
        print(f"Warning: unexpected image name format: {img_name}")
        return 0
    cam = parts[0]
    scene = parts[1]
    frame = parts[2]
    cameraIndx = int(cam.replace("camera", ""))
    sceneIndx = sceneList.index(scene)
    frameIndx = int(frame)
    imageId = int(f"{cameraIndx}{sceneIndx}{frameIndx}")
    return imageId

print(f"Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
output = []

for test_dir in TEST_DIRS:
    if not test_dir.exists():
        print(f"Directory not found: {test_dir}")
        continue

    print(f"🔍 Running inference on: {test_dir}")
    results = model.predict(source=test_dir, imgsz=960, conf=0.25, iou=0.45, verbose=False)

    for r in results:
        img_name = Path(r.path).name
        image_id = get_image_id(img_name)

        for box in r.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            output.append({
                "image_id": image_id,
                "category_id": cls_id,
                "bbox": [x1, y1, w, h],
                "score": conf
            })

with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)

print(f"Submission file saved to: {OUT_JSON}")
print(f"Total detections: {len(output)}")
