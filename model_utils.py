import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

_model = None

def load_model(weights_path: str = "best.pt") -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(weights_path)
    return _model

def predict_image(image: np.ndarray, weights_path: str = "best.pt", conf: float = 0.25) -> tuple[np.ndarray, list]:
    model = load_model(weights_path)
    results = model.predict(image, conf=conf, verbose=False)[0]
    annotated = results.plot()
    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = round(float(box.conf[0]), 3)
        detections.append({"bbox": [x1, y1, x2, y2], "confidence": confidence, "label": "pothole"})
    return annotated, detections

def predict_pil(pil_image: Image.Image, weights_path: str = "best.pt", conf: float = 0.25) -> tuple[Image.Image, list]:
    img_np = np.array(pil_image.convert("RGB"))
    annotated_np, detections = predict_image(img_np, weights_path, conf)
    return Image.fromarray(annotated_np), detections

def predict_video_frame(frame: np.ndarray, model: YOLO, conf: float = 0.25) -> tuple[np.ndarray, int]:
    results = model.predict(frame, conf=conf, verbose=False)[0]
    return results.plot(), len(results.boxes)
