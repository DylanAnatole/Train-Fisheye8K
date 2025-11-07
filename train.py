import sys, shutil, json
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import torch
from ultralytics import YOLO


FISHEYE8K_ROOT = Path(r"F:\N5K1\thi giac may tinh\fisheye\Fisheye8K_all_including_train&test")
WORKDIR = Path(r"F:\N5K1\thi giac may tinh\fisheye\output_aicity2025_fast")
DATASETS_DIR = WORKDIR / "datasets"
TARGET_YOLO = DATASETS_DIR / "fisheye8k_yolo"

CLASS_NAMES = ["Bus", "Bike", "Car", "Pedestrian", "Truck"]
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}

def coco_to_yolo_one_bbox(x, y, w, h, img_w, img_h):
    cx = (x + w/2) / img_w
    cy = (y + h/2) / img_h
    return cx, cy, w/img_w, h/img_h

def convert_coco_split(images_dir: Path, coco_json_path: Path, yolo_img_dir: Path, yolo_lbl_dir: Path):
    print(f"Converting COCO -> YOLO: {coco_json_path.name}")
    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    img_dict = {img["id"]: img for img in coco["images"]}
    anns_by_img = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    cat_map = {}
    if "categories" in coco:
        for c in coco["categories"]:
            cat_map[c["id"]] = CLASS_TO_ID.get(c["name"], c["id"])

    for img_id, info in tqdm(img_dict.items(), desc=f"Converting {coco_json_path.stem}"):
        fn = info["file_name"]
        src_img = images_dir / fn
        if not src_img.exists():
            continue
        shutil.copy2(src_img, yolo_img_dir / fn)
        W, H = info.get("width"), info.get("height")
        if W is None or H is None:
            with Image.open(src_img) as im:
                W, H = im.size
        lines = []
        for ann in anns_by_img.get(img_id, []):
            x, y, w, h = ann["bbox"]
            cx, cy, nw, nh = coco_to_yolo_one_bbox(x, y, w, h, W, H)
            cat = cat_map.get(ann["category_id"], ann["category_id"])
            lines.append(f"{cat} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (yolo_lbl_dir / (Path(fn).stem + ".txt")).write_text("\n".join(lines))


if __name__ == '__main__':
    print("FishEye8K root:", FISHEYE8K_ROOT, "exists:", FISHEYE8K_ROOT.exists())

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    (TARGET_YOLO / "images" / "train").mkdir(parents=True, exist_ok=True)
    (TARGET_YOLO / "images" / "val").mkdir(parents=True, exist_ok=True)
    (TARGET_YOLO / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (TARGET_YOLO / "labels" / "val").mkdir(parents=True, exist_ok=True)

    yaml_path = TARGET_YOLO / "fisheye8k.yaml"
    if not yaml_path.exists():
        print("Converting dataset to YOLO format...")
        convert_coco_split(FISHEYE8K_ROOT / "train" / "images",
                           FISHEYE8K_ROOT / "train" / "train.json",
                           TARGET_YOLO / "images" / "train",
                           TARGET_YOLO / "labels" / "train")
        convert_coco_split(FISHEYE8K_ROOT / "test" / "images",
                           FISHEYE8K_ROOT / "test" / "test.json",
                           TARGET_YOLO / "images" / "val",
                           TARGET_YOLO / "labels" / "val")
        yaml_text = f"""
path: {TARGET_YOLO.as_posix()}
train: images/train
val: images/val
names:
  0: Bus
  1: Bike
  2: Car
  3: Pedestrian
  4: Truck
"""
        yaml_path.write_text(yaml_text)
        print("Data YAML ready:", yaml_path)
    else:
        print("Dataset already converted — skipping conversion")


    device = "0" if torch.cuda.is_available() else "cpu"
    print("Training on device:", device)

    BASE_MODEL = "yolov8l.pt"
    EPOCHS = 200
    BATCH = 8
    IMG_SIZE = 960

    model = YOLO(BASE_MODEL)
    results = model.train(
        data=yaml_path.as_posix(),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=device,
        workers=4,
        patience=30,
        cos_lr=True,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.01,
        dropout=0.05,
        amp=True,
        deterministic=True,
        project=WORKDIR.as_posix(),
        name="fisheye_yolov8l_fast",
        exist_ok=True,
        cache="disk",
        degrees=10.0,
        translate=0.25,
        scale=0.6,
        shear=2.0,
        fliplr=0.5,
        flipud=0.2,
        mosaic=1.0,
        mixup=0.2,
        copy_paste=0.15,
        erasing=0.4,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.45,
        close_mosaic=10,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining completed! Best checkpoint: {best_pt}")
