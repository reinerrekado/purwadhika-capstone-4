"""Melatih satu eksperimen YOLO, mengujinya di data uji, lalu mencatat hasilnya.

Cara pakai:  python train.py <nama> <bobot_awal> <dataset.yaml> <augmentasi> [epoch]
Contoh:      python train.py E3_n_clean_photometric yolo26n.pt data/dataset.yaml photometric
"""
import csv
import sys
import time
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent
RUNS = str(HERE / "runs")
RESULTS = HERE / "experiments.csv"

# Tiga cara augmentasi yang dibandingkan.
NO_GEOMETRY = dict(translate=0.0, scale=0.0, fliplr=0.0, mosaic=0.0)
AUGMENTATION = {
    "default": {},  # bawaan Ultralytics: warna + geser, skala, balik horizontal, mosaic
    "photometric": NO_GEOMETRY,  # hanya warna dan cahaya (saran soal)
    "none": dict(NO_GEOMETRY, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0),  # tanpa augmentasi
}


def test_and_log(name, best_path, weights, data, augmentation, epochs, minutes):
    """Uji bobot terbaik di data uji, lalu catat satu baris hasil ke experiments.csv."""
    # Data uji tidak pernah dilihat saat training.
    test = YOLO(best_path).val(data=data, split="test", project=RUNS, name=name + "_test", exist_ok=True)

    row = {
        "name": name,
        "weights": weights,
        "data": Path(data).parent.name,
        "augmentation": augmentation,
        "epochs": epochs,
        "mAP50": round(test.box.map50, 4),
        "mAP50-95": round(test.box.map, 4),
        "precision": round(test.box.mp, 4),
        "recall": round(test.box.mr, 4),
    }
    for class_number, ap50 in zip(test.box.ap_class_index, test.box.ap50):
        row[f"AP50_{test.names[class_number]}"] = round(float(ap50), 4)
    row["minutes"] = minutes

    is_new_file = not RESULTS.exists()
    with RESULTS.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)


def main(name, weights, data, augmentation, epochs=30):
    start = time.time()

    # Latih. Bobot terbaik dipilih otomatis dari data validasi.
    model = YOLO(weights)
    model.train(data=data, epochs=int(epochs), imgsz=640, batch=16, seed=0,
                project=RUNS, name=name, exist_ok=True, **AUGMENTATION[augmentation])

    minutes = round((time.time() - start) / 60, 1)
    test_and_log(name, model.trainer.best, weights, data, augmentation, epochs, minutes)


if __name__ == "__main__":  # wajib di Windows, karena pemuat data memakai banyak proses
    main(*sys.argv[1:])
