# IMPORTS
from pathlib import Path
from PIL import Image, ImageDraw
import json

from ultralytics import YOLO
from huggingface_hub import hf_hub_download


# CONFIG
IMAGE_PATH = r"C:/Users/-/Desktop/Master2/TP_YOLOGEN/images/Le_Roman_de_la_Rose.jpeg"
OUTPUT_DIR = Path("yologen_output")

HF_MODEL_ID = "magistermilitum/YOLO_manuscripts"
HF_TOKEN = None


# LOAD MODEL
def load_model():
    model_path = hf_hub_download(
        repo_id=HF_MODEL_ID,
        filename="best.pt",
        token=HF_TOKEN
    )
    return YOLO(model_path)


# DIAGNOSE
def diagnose_thresholds(model, image_path):
    thresholds = [0.50, 0.25, 0.10, 0.05, 0.01]

    for conf in thresholds:
        results = model.predict(
            source=str(image_path),
            conf=conf,
            iou=0.45,
            imgsz=1280,
            verbose=False
        )

        r = results[0]

        if r.obb is not None and len(r.obb) > 0:
            return r, conf

    return results[0], 0.01


# VISUALIZE
def visualize(results, img_pil, conf, save_path):
    img = img_pil.copy()
    draw = ImageDraw.Draw(img)

    if results.obb is not None:
        for box in results.obb:
            pts = box.xyxyxyxy[0].cpu().numpy().reshape(4, 2)

            draw.line([tuple(pts[0]), tuple(pts[1])], fill="red", width=3)
            draw.line([tuple(pts[1]), tuple(pts[2])], fill="red", width=3)
            draw.line([tuple(pts[2]), tuple(pts[3])], fill="red", width=3)
            draw.line([tuple(pts[3]), tuple(pts[0])], fill="red", width=3)

    img.save(save_path)


# EXPORT JSON
def report_and_export(results, conf, save_path):
    data = {"confidence": conf, "detections": []}

    if results.obb is not None:
        for box in results.obb:
            pts = box.xyxyxyxy[0].cpu().numpy().reshape(4, 2)
            data["detections"].append({"points": pts.tolist()})

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


# MAIN
def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    model = load_model()

    results, conf = diagnose_thresholds(model, IMAGE_PATH)

    img_pil = Image.open(IMAGE_PATH).convert("RGB")

    visualize(results, img_pil, conf, OUTPUT_DIR / "yologen_detections.jpg")

    report_and_export(results, conf, OUTPUT_DIR / "yologen_detections.json")

    print("Pipeline terminé ✔")


# EXECUTION
if __name__ == "__main__":
    main()