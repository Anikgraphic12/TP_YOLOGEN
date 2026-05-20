from pathlib import Path
from PIL import Image, ImageDraw
import json

from ultralytics import YOLO
from huggingface_hub import hf_hub_download


# -----------------------------
# CONFIG
# -----------------------------
IMAGE_PATH = r"C:/Users/-/Desktop/Master2/TP_YOLOGEN/images/Le_Roman_de_la_Rose.jpeg"
OUTPUT_DIR = Path("yologen_output")

HF_MODEL_ID = "magistermilitum/YOLO_manuscripts"
HF_TOKEN = None


# -----------------------------
# LOAD MODEL
# -----------------------------
def load_model() -> YOLO:
    model_path = hf_hub_download(
        repo_id=HF_MODEL_ID,
        filename="best.pt",
        token=HF_TOKEN
    )

    print(f"Modèle chargé : {model_path}")
    return YOLO(model_path)


# -----------------------------
# DIAGNOSE + DETECTION
# -----------------------------
def diagnose_thresholds(model, image_path):

    print("\n--- Diagnostic des seuils ---")

    # seuils testés (équilibré)
    thresholds = [0.30, 0.20, 0.10, 0.05, 0.01]

    for conf in thresholds:

        results = model.predict(
            source=str(image_path),
            conf=conf,
            iou=0.30,
            imgsz=1600,
            verbose=False
        )

        r = results[0]

        if r.obb is not None and len(r.obb) > 0:
            print(f"Seuil retenu : {conf} → {len(r.obb)} détections")
            return r, conf

        else:
            print(f"Seuil {conf} → aucune détection")

    print("Aucune détection trouvée même à 0.01")
    return results[0], 0.01


# -----------------------------
# VISUALIZATION
# -----------------------------
def visualize(results, img_pil, conf, save_path):

    img = img_pil.copy()
    draw = ImageDraw.Draw(img)

    if results.obb is None:
        print("Aucune OBB à afficher")
        img.save(save_path)
        return

    for box in results.obb:

        pts = box.xyxyxyxy[0].cpu().numpy().reshape(4, 2)

        # dessin OBB
        draw.line([tuple(pts[0]), tuple(pts[1])], fill="red", width=3)
        draw.line([tuple(pts[1]), tuple(pts[2])], fill="red", width=3)
        draw.line([tuple(pts[2]), tuple(pts[3])], fill="red", width=3)
        draw.line([tuple(pts[3]), tuple(pts[0])], fill="red", width=3)

    img.save(save_path)
    print(f"Image sauvegardée : {save_path}")


# -----------------------------
# JSON EXPORT
# -----------------------------
def report_and_export(results, conf, save_path):

    data = {
        "confidence": conf,
        "detections": []
    }

    if results.obb is not None:

        for box in results.obb:

            pts = box.xyxyxyxy[0].cpu().numpy().reshape(4, 2)

            data["detections"].append({
                "points": pts.tolist()
            })

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    print(f"JSON sauvegardé : {save_path}")


# -----------------------------
# MAIN
# -----------------------------
def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. load model
    model = load_model()

    # 2. image
    img_pil = Image.open(IMAGE_PATH).convert("RGB")

    # 3. inference + seuil automatique
    results, conf = diagnose_thresholds(model, IMAGE_PATH)

    # 4. image annotée
    visualize(
        results,
        img_pil,
        conf,
        OUTPUT_DIR / "yologen_detections.jpg"
    )

    # 5. JSON export
    report_and_export(
        results,
        conf,
        OUTPUT_DIR / "yologen_detections.json"
    )

    print("\nPipeline terminé ✔")


# -----------------------------
# EXECUTION
# -----------------------------
if __name__ == "__main__":
    main()