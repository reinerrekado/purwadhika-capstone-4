"""Menutup kendaraan yang tidak diberi label di data latih.

Masalah: banyak gambar latih berisi kendaraan tanpa label. Saat training, model
diajari bahwa kendaraan itu "bukan apa-apa", sehingga ia belajar mengabaikan kendaraan.
Solusi: detektor umum mencari mobil dan bus; yang belum berlabel ditutup kotak abu-abu.
Data validasi dan data uji tidak disentuh.

Cara pakai:  python mask_unlabeled.py <folder_dataset_bersih> <folder_dataset_tertutup>
"""
import shutil
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

from prepare_data import write_yaml

CAR_AND_BUS = [2, 5]  # nomor kelas mobil dan bus pada detektor umum (COCO)
GRAY = (114, 114, 114)


def read_labels(label_file, width, height):
    """Baca label YOLO menjadi kotak piksel: (kiri, atas, kanan, bawah)."""
    boxes = []
    for line in label_file.read_text().splitlines():
        _, x, y, w, h = [float(v) for v in line.split()]
        boxes.append(((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def covered_by(box, label):
    """Bagian 'box' (0 sampai 1) yang berada di dalam kotak 'label'."""
    overlap_w = min(box[2], label[2]) - max(box[0], label[0])
    overlap_h = min(box[3], label[3]) - max(box[1], label[1])
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    return overlap_w * overlap_h / ((box[2] - box[0]) * (box[3] - box[1]))


def is_unlabeled(box, labels):
    """Kendaraan dianggap belum berlabel bila kurang dari separuhnya tertutup label mana pun."""
    return all(covered_by(box, label) < 0.5 for label in labels)


if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    shutil.copytree(source / "valid", target / "valid")  # validasi dan uji disalin apa adanya
    shutil.copytree(source / "test", target / "test")
    shutil.copytree(source / "train" / "labels", target / "train" / "labels")
    (target / "train" / "images").mkdir()

    detector = YOLO("yolo26m.pt")  # hanya dipakai untuk mencari kendaraan, bukan model akhir
    masked_images = masked_vehicles = 0
    for image_file in sorted((source / "train" / "images").iterdir()):
        image = cv2.imread(str(image_file))
        height, width = image.shape[:2]
        labels = read_labels(source / "train" / "labels" / (image_file.stem + ".txt"), width, height)
        found = detector.predict(image, classes=CAR_AND_BUS, conf=0.5, imgsz=1280, verbose=False)[0].boxes.xyxy.tolist()
        unlabeled = [box for box in found if is_unlabeled(box, labels)]
        for left, top, right, bottom in unlabeled:
            cv2.rectangle(image, (int(left), int(top)), (int(right), int(bottom)), GRAY, thickness=-1)
        if unlabeled:
            cv2.imwrite(str(target / "train" / "images" / image_file.name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            masked_images += 1
            masked_vehicles += len(unlabeled)
        else:
            shutil.copy(image_file, target / "train" / "images" / image_file.name)

    write_yaml(target)
    print(f"{masked_vehicles} kendaraan tanpa label ditutup, di {masked_images} gambar")
