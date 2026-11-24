"""Uji lapangan: membandingkan deteksi model dengan tanda manual pada foto jalan sungguhan.

Tiap kendaraan di foto ditandai manusia dengan satu titik (lihat tandai.html).
Sebuah deteksi dihitung "ketemu" bila kotaknya memuat titik yang belum terpakai.

Cara pakai:  python field_test.py <model.pt> <folder_foto> [ukuran_gambar] [ambang_keyakinan]
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO


def match(boxes, points):
    """Pasangkan kotak deteksi dengan titik tanda, satu kotak untuk satu titik.

    boxes  : daftar (kiri, atas, kanan, bawah, jenis), koordinat 0 sampai 1, urut dari yang paling yakin
    points : daftar {"x", "y", "k"} dari tanda manual
    """
    used = set()
    result = {"benar": 0, "salah_jenis": 0, "berlebih": 0}
    for left, top, right, bottom, kind in boxes:
        inside = [i for i, p in enumerate(points)
                  if i not in used and left <= p["x"] <= right and top <= p["y"] <= bottom]
        if not inside:
            result["berlebih"] += 1  # kotak tanpa kendaraan bertanda
            continue
        same_kind = [i for i in inside if points[i]["k"] == kind]
        chosen = (same_kind or inside)[0]
        used.add(chosen)
        result["benar" if points[chosen]["k"] == kind else "salah_jenis"] += 1
    result["terlewat"] = len(points) - len(used)
    return result


def field_test(model_path, folder, image_size=1280, confidence=0.25):
    model = YOLO(model_path)
    marks = json.loads((Path(folder) / "tanda_kendaraan.json").read_text())["marks"]
    total = {"benar": 0, "salah_jenis": 0, "berlebih": 0, "terlewat": 0}
    for file_name, points in marks.items():
        found = model.predict(str(Path(folder) / file_name), imgsz=int(image_size), conf=float(confidence), verbose=False)[0]
        boxes = [(*box, model.names[int(kind)]) for box, kind in zip(found.boxes.xyxyn.tolist(), found.boxes.cls)]
        boxes = [b for b in boxes if b[4] in ("bus", "car", "van")]  # truck (E13) tidak ada di kunci jawaban, jadi diabaikan
        for key, value in match(boxes, points).items():
            total[key] += value
    marked = total["benar"] + total["salah_jenis"] + total["terlewat"]
    total["ketemu_persen"] = round(100 * (total["benar"] + total["salah_jenis"]) / marked, 1)
    return total


if __name__ == "__main__":
    print(field_test(*sys.argv[1:]))
