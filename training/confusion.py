"""Confusion matrix di test set pada confidence threshold aplikasi (0.25).

Bawaan Ultralytics menggambar matrix pada confidence 0.001, sehingga kolom background penuh deteksi berkeyakinan sangat rendah.
Cara pakai:  python confusion.py <dataset.yaml> <keluaran.json> <nama_run> [nama_run ...]
Hasil: gambar matrix di runs/<nama_run>_test_conf025/ dan angkanya di berkas JSON.
"""
import json, sys
from pathlib import Path
from ultralytics import YOLO

RUNS = Path(__file__).parent / "runs"

if __name__ == "__main__":   # wajib di Windows: tanpa ini, proses pemuat data menjalankan ulang skrip
    data, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    result = {}
    for name in names:
        model = YOLO(str(RUNS / name / "weights" / "best.pt"))
        r = model.val(data=data, split="test", conf=0.25, workers=0, project=str(RUNS), name=name + "_test_conf025", exist_ok=True)
        result[name] = r.confusion_matrix.matrix.tolist()   # baris = prediksi, kolom = label asli; urutan: bus, car, van, background
        print(name, result[name], flush=True)
    json.dump(result, open(out, "w"), indent=1)
