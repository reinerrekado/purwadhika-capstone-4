"""Deteksi kendaraan pada satu gambar: muat model, jalankan inference, hitung per class, dan gambar bounding box."""
from collections import Counter

import cv2
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"           # model E12 (YOLO26n)
CLASSES = ["car", "van", "bus"]         # urutan selalu car, van, bus
NON_CLASS = "non class"                 # kendaraan yang bukan class E12 (truk, pikap, truk boks), dari model COCO di video

# Warna bounding box dalam urutan OpenCV (biru, hijau, merah), dari token design system
COLORS = {"car": (214, 87, 21), "van": (154, 50, 168), "bus": (34, 164, 224), NON_CLASS: (255, 255, 255)}
TEXT_ON = {"car": (255, 255, 255), "van": (255, 255, 255), "bus": (18, 25, 28), NON_CLASS: (18, 25, 28)}


def load_model():
    return YOLO(MODEL_PATH)


def detect(model, image, conf=0.25, imgsz=640):
    """Satu inference. Hasil: daftar (class, confidence, x1, y1, x2, y2) dalam piksel."""
    result = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
    boxes = []
    for (x1, y1, x2, y2), k, c in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        boxes.append((model.names[int(k)], c, int(x1), int(y1), int(x2), int(y2)))
    return boxes


def count(boxes):
    """Jumlah bounding box per class, dalam urutan car, van, bus."""
    tally = Counter(box[0] for box in boxes)
    return {name: tally.get(name, 0) for name in CLASSES}


def draw(image, boxes, labels=None):
    """Gambar bounding box dan labelnya di salinan gambar. labels: teks pengganti per box (dipakai untuk ID di video)."""
    out = image.copy()
    scale = max(out.shape[:2]) / 1280                      # tebal garis dan huruf ikut ukuran gambar
    thick, font = max(2, round(2 * scale)), 0.5 * max(scale, 0.8)
    for n, (name, conf, x1, y1, x2, y2) in enumerate(boxes):
        text = labels[n] if labels else f"{name} {conf:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[name], thick)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        top = max(y1 - h - 8, 0)
        cv2.rectangle(out, (x1, top), (x1 + w + 8, top + h + 8), COLORS[name], -1)
        cv2.putText(out, text, (x1 + 4, top + h + 4), cv2.FONT_HERSHEY_SIMPLEX, font, TEXT_ON[name], 1, cv2.LINE_AA)
    return out
