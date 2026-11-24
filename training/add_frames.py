"""Mengubah frame CCTV yang dilabeli sendiri menjadi data latih tambahan.

Masalah: dataset hampir tidak punya contoh bus dan van dari sudut CCTV, sehingga model menyebutnya car.
Solusi: frame dari kamera tujuan dilabeli sendiri (human-in-the-loop) lalu ditambahkan ke data latih (domain adaptation).
E11: Cawang dan Cikupa (22 November). E12: ditambah Cimanggis (22 November); uji memakai rekaman Cimanggis hari lain.
Parkiran tidak dipakai melatih, supaya tetap menjadi kamera yang belum pernah dilihat model.

Cara pakai:  python add_frames.py <label.json> <folder_frame> <folder_keluaran> [kamera,kamera] [truk]
Contoh E12:  python add_frames.py label_reiner_cimanggis_24nov.json frames dataset_cimanggis/train cimanggis
Contoh E13:  ... cimanggis truk   (kotak "truk" ditulis sebagai class 3, truck; tanpa "truk", kotak truk dibuang)
"""
import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

from mask_unlabeled import CAR_AND_BUS, GRAY, covered_by, is_unlabeled

TRAIN_CAMERAS = ("cawang", "cikupa")   # bawaan E11; E12 memberi "cimanggis" lewat argumen keempat
CLASS_NUMBER = {"bus": 0, "car": 1, "van": 2}  # "truk" tidak punya nomor: sengaja tidak dilabeli (E11, E12)
CLASS_NUMBER_TRUK = {"bus": 0, "car": 1, "van": 2, "truk": 3}  # E13: truk menjadi class ke-4 (truck)
REPEAT = 3  # tiap gambar disalin 3 kali, supaya tidak tenggelam di antara 8.483 gambar lama


def to_pixels(items, width, height):
    """Ubah kotak 0 sampai 1 dari alat label menjadi (class, kotak piksel)."""
    return [(item["k"], (item["b"][0] * width, item["b"][1] * height, item["b"][2] * width, item["b"][3] * height))
            for item in items]


def mask_unlabeled_vehicles(image, boxes, detector):
    """Tutup kendaraan yang tidak diberi kotak (biasanya kecil dan jauh). Truk tidak ditutup: ia harus tetap terlihat."""
    found = detector.predict(image, classes=CAR_AND_BUS, conf=0.5, imgsz=1280, verbose=False)[0].boxes.xyxy.tolist()
    unlabeled = [box for box in found if is_unlabeled(box, boxes)]
    for left, top, right, bottom in unlabeled:
        cv2.rectangle(image, (int(left), int(top)), (int(right), int(bottom)), GRAY, thickness=-1)
    return len(unlabeled)


def cut(image, labels, left, top, right, bottom, numbers=CLASS_NUMBER):
    """Potong satu bagian gambar. Kotak ikut dipotong; yang tersisa kurang dari separuh dibuang."""
    piece, lines = image[top:bottom, left:right], []
    width, height = right - left, bottom - top
    for name, box in labels:
        if name not in numbers or covered_by(box, (left, top, right, bottom)) < 0.5:
            continue
        x1, y1 = max(box[0], left) - left, max(box[1], top) - top
        x2, y2 = min(box[2], right) - left, min(box[3], bottom) - top
        lines.append(f"{numbers[name]} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return piece, lines


if __name__ == "__main__":
    answers, frames, target = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
    (target / "images").mkdir(parents=True)
    (target / "labels").mkdir()
    cameras = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else TRAIN_CAMERAS
    numbers = CLASS_NUMBER_TRUK if len(sys.argv) > 5 and sys.argv[5] == "truk" else CLASS_NUMBER
    detector = YOLO(str(Path(__file__).parent / "yolo26m.pt"))  # hanya untuk mencari kendaraan tanpa kotak

    count = dict.fromkeys(["frame", "gambar", "bus", "car", "van", "truk", "ditutup"], 0)
    for name in sorted(answers["done"]):  # hanya frame yang sudah diperiksa manusia
        if not name.startswith(cameras):
            continue
        image = cv2.imread(str(frames / name))
        height, width = image.shape[:2]
        labels = to_pixels(answers["labels"][name], width, height)
        count["ditutup"] += mask_unlabeled_vehicles(image, [box for _, box in labels], detector)
        count["frame"] += 1

        # Gambar utuh, ditambah 4 potongan. Di potongan, kendaraan tampil 2 kali lebih besar:
        # seukuran dengan saat aplikasi membaca frame pada imgsz 1280.
        half_w, half_h = width // 2, height // 2
        parts = [(0, 0, width, height), (0, 0, half_w, half_h), (half_w, 0, width, half_h),
                 (0, half_h, half_w, height), (half_w, half_h, width, height)]
        for number, part in enumerate(parts):
            piece, lines = cut(image, labels, *part, numbers=numbers)
            if number > 0 and not lines:
                continue  # potongan tanpa kendaraan (aspal kosong) tidak dipakai
            for copy in range(REPEAT):
                stem = f"{Path(name).stem}_p{number}_r{copy}"
                cv2.imwrite(str(target / "images" / (stem + ".jpg")), piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (target / "labels" / (stem + ".txt")).write_text("\n".join(lines))
                count["gambar"] += 1
            for line in lines:
                count[["bus", "car", "van", "truk"][int(line[0])]] += 1  # dihitung sekali, bukan per salinan

    print(count)
