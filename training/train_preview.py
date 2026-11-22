"""Training pratinjau di split 80:20 tanpa validation, lalu uji di test.

val=False: tidak ada validasi per epoch, jadi test tidak ikut memilih epoch.
Bobot yang diuji adalah last.pt (epoch terakhir).
Cara pakai: python train_preview.py <nama> <dataset.yaml> [epoch] [batch] [imgsz]
"""
import sys
import time

from ultralytics import YOLO

RUNS = "D:/capstone4/repo/training/runs"


def main(name, data, epochs=30, batch=32, imgsz=224):
    epochs, batch, imgsz = int(epochs), int(batch), int(imgsz)
    start = time.time()
    model = YOLO("D:/capstone4/repo/training/yolo26n.pt")
    model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, val=False, seed=0, workers=2,
                project=RUNS, name=name, exist_ok=True)
    minutes = round((time.time() - start) / 60, 1)
    r = YOLO(f"{RUNS}/{name}/weights/last.pt").val(data=data, split="test", imgsz=imgsz, batch=batch,
                                                   workers=2, project=RUNS, name=name + "_test", exist_ok=True)
    ap = {r.names[c]: round(float(a), 4) for c, a in zip(r.box.ap_class_index, r.box.ap50)}
    print(f"HASIL {name}: {minutes} menit | mAP50 {r.box.map50:.4f} | mAP50-95 {r.box.map:.4f} | "
          f"P {r.box.mp:.3f} | R {r.box.mr:.3f} | AP50 {ap}")


if __name__ == "__main__":  # wajib di Windows: proses pemuat data mengimpor ulang file ini
    main(*sys.argv[1:])
