"""Menutup truk yang tidak berlabel di gambar latih dataset Purwadhika (untuk E13, model dengan class truck).

Masalah: dataset Purwadhika tidak punya class truk. Bila class truck ditambahkan dari frame CCTV kita, truk tanpa label
di dataset Purwadhika mengajarkan hal sebaliknya ("truk = bukan apa-apa").
Solusi: detektor umum (YOLO26m COCO, class truck) mencari truk; yang belum tertutup label mana pun ditutup abu-abu.
Data validasi dan data uji disalin apa adanya.

Cara pakai:  python mask_trucks.py <folder_dataset_masked> <folder_keluaran>
"""
import shutil
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from mask_unlabeled import GRAY, is_unlabeled, read_labels

TRUCK = [7]  # nomor class truck pada detektor umum (COCO)

if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    shutil.copytree(source / "valid", target / "valid")
    shutil.copytree(source / "test", target / "test")
    shutil.copytree(source / "train" / "labels", target / "train" / "labels", ignore=shutil.ignore_patterns("*.cache"))
    (target / "train" / "images").mkdir()

    detector = YOLO(str(Path(__file__).parent / "yolo26m.pt"))
    files = sorted((source / "train" / "images").iterdir())
    masked_images = masked_trucks = 0
    start = time.time()
    for n, image_file in enumerate(files, 1):
        image = cv2.imread(str(image_file))
        height, width = image.shape[:2]
        labels = read_labels(source / "train" / "labels" / (image_file.stem + ".txt"), width, height)
        found = detector.predict(image, classes=TRUCK, conf=0.5, imgsz=1280, verbose=False)[0].boxes.xyxy.tolist()
        unlabeled = [box for box in found if is_unlabeled(box, labels)]
        for left, top, right, bottom in unlabeled:
            cv2.rectangle(image, (int(left), int(top)), (int(right), int(bottom)), GRAY, thickness=-1)
        if unlabeled:
            cv2.imwrite(str(target / "train" / "images" / image_file.name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            masked_images += 1
            masked_trucks += len(unlabeled)
        else:
            shutil.copy(image_file, target / "train" / "images" / image_file.name)
        if n % max(len(files) // 20, 1) == 0:   # kemajuan tiap 5%
            took = time.time() - start
            print(f"  {n / len(files):4.0%} · {n} dari {len(files)} gambar · {took:.0f} dtk berjalan · sisa ±{took / n * (len(files) - n):.0f} dtk", flush=True)
    print(f"{masked_trucks} truk tanpa label ditutup, di {masked_images} gambar latih")
