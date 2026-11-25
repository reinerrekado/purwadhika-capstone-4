"""Video: tracking dan line crossing, frame demi frame.

Dipakai di dua tempat dengan kode yang sama:
1. Aplikasi (halaman Coba): video contoh 30 detik dijalankan langsung di CPU server.
2. PC ber-GPU, sebelum aplikasi dipakai: rekaman penuh diproses menjadi video hasil dan hitungan untuk halaman Pantau.
   python -m vehicle.video <video> <keluaran.mp4> <keluaran.json> <ruas|gpo>
"""
import json
import sys
import time

import cv2
from ultralytics import YOLO

from vehicle.detect import CLASSES, MODEL_PATH, NON_CLASS, draw

# Kendaraan bukan class (truk, pikap, truk boks): model E12 tidak mengenalnya. Model umum YOLO26m pretrained COCO
# punya class truck (nomor 7), jadi model itu dipakai khusus untuk mencari kendaraan ini.
OTHER_PATH = "models/yolo26m_coco.pt"
TRUCK = [7]
NAMES = CLASSES + [NON_CLASS]
OVERLAP = 0.5       # dua kotak dianggap kendaraan yang sama bila IoU-nya minimal 0,5

# Pengaturan tiap kasus. line: posisi counting line dari atas frame (0-1).
# point: titik acuan bounding box yang harus melintasi garis (tengah untuk CCTV, bawah untuk gerbang).
# ways: nama arah saat titik bergerak ke atas frame, lalu ke bawah frame.
# zone: batas atas zona hitung (0-1). Bounding box di atas batas ini tidak digambar: di sana kendaraan masih sangat kecil
# dan class-nya sering salah (truk berlabel bus). Deteksi, tracking, dan hitungan tidak berubah; garis hitung ada di dalam zona.
SETTINGS = {
    "ruas": {"line": 0.38, "point": "tengah", "ways": ("Arah Cimanggis", "Arah Cibitung"), "stride": 2, "zone": 0.28},
    "gpo": {"line": 0.64, "point": "bawah", "ways": ("Keluar", "Masuk"), "stride": 3, "zone": 0.0},
}


def iou(a, b):
    """Seberapa bertumpuk dua kotak: 0 = terpisah, 1 = sama persis."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def run(path, case, conf=0.25, imgsz=640, panel=True):
    """Generator. Tiap frame yang diambil menghasilkan (frame bergambar, hitungan sejauh ini, detik video).
    panel=False: hitungan tidak digambar di frame (halaman Coba sudah menampilkannya di atas video)."""
    s = SETTINGS[case]
    up, down = s["ways"]
    model, other = YOLO(MODEL_PATH), YOLO(OTHER_PATH)   # model baru tiap video, supaya ID tracking mulai dari nol
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    last_y, counted = {}, {}                 # posisi terakhir tiap ID, dan ID yang sudah dihitung
    counts = {way: {name: 0 for name in NAMES} for way in s["ways"]}
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % s["stride"] == 0:
            height = frame.shape[0]
            found = []                               # (model, ID, class, confidence, kotak) dari kedua model
            for source, m, extra in (("e12", model, {}), ("coco", other, {"classes": TRUCK})):
                result = m.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, imgsz=imgsz, verbose=False, **extra)[0]
                ids = result.boxes.id.int().tolist() if result.boxes.id is not None else []
                for box, k, c, i in zip(result.boxes.xyxy.tolist(), result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), ids):
                    found.append((source, i, model.names[k] if source == "e12" else NON_CLASS, c, box))
            vans = [box for source, _, name, _, box in found if name == "van"]
            trucks = [box for source, _, name, _, box in found if source == "coco"]
            boxes, labels = [], []
            for source, i, name, c, box in found:
                # Kendaraan yang dilihat dua model (kotak bertumpuk) dihitung sekali. Aturannya: bila E12 menyebutnya van,
                # van yang dipakai (model COCO sering menyebut van dan minibus sebagai truk); selain itu non class.
                if source == "e12":
                    own = name == "van" or not any(iou(box, t) >= OVERLAP for t in trucks)
                else:
                    own = not any(iou(box, v) >= OVERLAP for v in vans)
                x1, y1, x2, y2 = box
                y = (y2 if s["point"] == "bawah" else (y1 + y2) / 2) / height
                # Line crossing: ID dihitung satu kali, saat titiknya pindah ke sisi garis yang lain.
                # Class yang dihitung = class pada frame saat melintasi garis. Majority vote (class terbanyak selama dilacak)
                # pernah dicoba dan tidak dipakai: van yang jauh sering terbaca car, jadi kebanyakan van ikut menjadi car.
                key = (source, i)
                if key in last_y and key not in counted:
                    way = down if last_y[key] < s["line"] <= y else up if last_y[key] > s["line"] >= y else None
                    if way:
                        counted[key] = way
                        if own:
                            counts[way][name] += 1
                last_y[key] = y
                if own and y >= s["zone"]:               # hanya kendaraan di dalam zona hitung yang digambar
                    boxes.append((name, c, int(x1), int(y1), int(x2), int(y2)))
                    labels.append(f"{name} ID {i}")
            yield draw_frame(frame, boxes, labels, s["line"], counts if panel else None, s["zone"]), counts, n / fps
        n += 1
    cap.release()


def draw_frame(frame, boxes, labels, line, counts, zone=0.0):
    """Bounding box dengan ID, counting line putih bertulisan, dan (bila counts diberikan) hitungan per arah dan per class di pojok kiri atas."""
    out = draw(frame, boxes, labels)
    h, w = out.shape[:2]
    y = int(line * h)
    cv2.line(out, (0, y), (w, y), (255, 255, 255), max(3, w // 400))
    tag(out, "counting line: kendaraan dihitung di sini" if w > h else "counting line", y)   # video tegak sempit: tulisan pendek
    if zone:                                             # batas zona hitung: garis tipis
        cv2.line(out, (0, int(zone * h)), (w, int(zone * h)), (255, 255, 255), 1)
        tag(out, "zona hitung: di atas garis ini kotak tidak digambar", int(zone * h), left=True)
    if counts is None:
        return out
    lines = [f"{way}: {sum(c.values())}  (" + ", ".join(f"{n} {c[n]}" for n in c) + ")" for way, c in counts.items()]
    scale = max(w, h) / 1280
    size = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, 2)[0] for t in lines]
    step = size[0][1] + int(14 * scale)
    cv2.rectangle(out, (0, 0), (max(s[0] for s in size) + int(32 * scale), step * len(lines) + int(14 * scale)), (255, 255, 255), -1)
    for n, t in enumerate(lines):
        cv2.putText(out, t, (int(16 * scale), step * (n + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (51, 26, 16), 2, cv2.LINE_AA)
    return out


def tag(out, text, y, left=False):
    """Tulisan kecil di ujung kanan (atau kiri) sebuah garis, supaya jelas garis itu apa."""
    scale = max(out.shape[:2]) / 1280 * 0.6
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = text_h // 2
    x = 0 if left else out.shape[1] - text_w - 2 * pad
    cv2.rectangle(out, (x, y - text_h - 2 * pad), (x + text_w + 2 * pad, y), (255, 255, 255), -1)
    cv2.putText(out, text, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (51, 26, 16), 1, cv2.LINE_AA)


if __name__ == "__main__":
    # Memproses rekaman penuh di PC: menulis video hasil dan hitungan akhir untuk halaman Pantau
    source, video_out, json_out, case = sys.argv[1:5]
    cap = cv2.VideoCapture(source)
    fps, total_frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    writer, start = None, time.time()
    for frame, counts, second in run(source, case):
        done = second / (total_frames / fps)
        if int(done * 20) > int((done - 1 / total_frames * SETTINGS[case]["stride"]) * 20):   # cetak tiap 5%
            took = time.time() - start
            print(f"  {done:4.0%} · detik video {second:.0f} · {took:.0f} dtk berjalan · sisa ±{took / max(done, 0.01) - took:.0f} dtk", flush=True)
        if writer is None:
            out_fps = fps / SETTINGS[case]["stride"]
            writer = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    s = SETTINGS[case]
    report = {"case": case, "seconds": round(total_frames / fps, 1), "counts": counts, "model": "E12 + YOLO26m COCO", "imgsz": 640, "conf": 0.25,
              "stride": s["stride"], "line": s["line"], "point": s["point"],
              "process_seconds": round(time.time() - start)}
    json.dump(report, open(json_out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False))
