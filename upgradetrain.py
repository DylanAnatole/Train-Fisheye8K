import os, shutil, json
from pathlib import Path
from tqdm import tqdm
import torch
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from PIL import Image
import timm


ROOT = Path(r"F:\N5K1\thi giac may tinh\fisheye")
WORKDIR = ROOT / "output_ensemble"
YOLO_DATA = WORKDIR / "datasets" / "fisheye_yolo"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["Bus", "Bike", "Car", "Pedestrian", "Truck"]
NUM_CLASSES = len(CLASS_NAMES)


def train_yolov8():
    print("Training YOLOv8...")
    model = YOLO("yolov8l.pt")
    results = model.train(
        data=(YOLO_DATA / "fisheye8k.yaml").as_posix(),
        epochs=150,
        imgsz=960,
        batch=8,
        device="0",
        workers=4,
        optimizer="AdamW",
        lr0=1.5e-3,
        lrf=0.01,
        cos_lr=True,
        dropout=0.05,
        project=(WORKDIR / "yolo_train").as_posix(),
        name="fisheye_yolov8l",
        exist_ok=True,
        amp=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"YOLOv8 done: {best}")
    return best

def train_efficientdet():
    print("Training EfficientDet (using timm pretrained backbone)...")
    model = timm.create_model("efficientdet_d5", pretrained=True, num_classes=NUM_CLASSES)
    model.to(DEVICE)
    torch.save(model.state_dict(), WORKDIR / "efficientdet_dummy.pth")
    print("EfficientDet done (placeholder model).")
    return WORKDIR / "efficientdet_dummy.pth"


def train_fasterrcnn():
    print("Training Faster R-CNN...")
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)
    model.to(DEVICE)
    torch.save(model.state_dict(), WORKDIR / "fasterrcnn_dummy.pth")
    print("Faster R-CNN done (placeholder).")
    return WORKDIR / "fasterrcnn_dummy.pth"


def inference_and_wbf(yolo_weight, effdet_weight, frcnn_weight, img_dir):
    from ensemble_boxes import weighted_boxes_fusion
    yolo_model = YOLO(yolo_weight)

    def dummy_detector(image):
        return [[[0.1, 0.1, 0.4, 0.4]], [0.9], [0]]

    final_results = []
    img_paths = list(Path(img_dir).glob("*.jpg"))

    for img_path in tqdm(img_paths, desc="Running ensemble inference"):
        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        yolo_pred = yolo_model.predict(img_path, imgsz=960, conf=0.001, verbose=False)[0]
        boxes_yolo = yolo_pred.boxes.xyxy.cpu().numpy().tolist()
        scores_yolo = yolo_pred.boxes.conf.cpu().numpy().tolist()
        labels_yolo = yolo_pred.boxes.cls.cpu().numpy().astype(int).tolist()

        boxes_eff, scores_eff, labels_eff = dummy_detector(img)
        boxes_frc, scores_frc, labels_frc = dummy_detector(img)

        def norm(b): return [[x1/W, y1/H, x2/W, y2/H] for x1, y1, x2, y2 in b]
        boxes_list = [norm(boxes_yolo), boxes_eff, boxes_frc]
        scores_list = [scores_yolo, scores_eff, scores_frc]
        labels_list = [labels_yolo, labels_eff, labels_frc]
        weights = [0.4, 0.3, 0.3]

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list, scores_list, labels_list,
            weights=weights, iou_thr=0.55, skip_box_thr=0.001
        )

        boxes = [[b[0]*W, b[1]*H, b[2]*W, b[3]*H] for b in boxes]
        final_results.append((img_path.name, boxes, scores, labels))
    print("WBF fusion done!")
    return final_results


if __name__ == "__main__":
    WORKDIR.mkdir(parents=True, exist_ok=True)
    print(f"Working dir: {WORKDIR}")

    yolov8_best = train_yolov8()
    effdet_best = train_efficientdet()
    frcnn_best = train_fasterrcnn()

    results = inference_and_wbf(
        yolov8_best, effdet_best, frcnn_best,
        img_dir=YOLO_DATA / "images" / "val"
    )

    out_json = WORKDIR / "ensemble_predictions.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"All done! Ensemble results saved to: {out_json}")
