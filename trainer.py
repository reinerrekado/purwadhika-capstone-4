"""Lalins, bagian training: dari dataset asli sampai model teruji. Dijalankan di PC ber-GPU.

Isi berkas ini, berurutan (sama dengan urutan kerjanya):
1. prepare   : label polygon diubah menjadi bounding box, image kembaran dibuang (mencegah data leakage).
2. mask      : kendaraan tanpa label di data train ditutup kotak abu-abu.
3. frames    : frame CCTV yang dilabeli sendiri dijadikan data train tambahan (domain adaptation).
4. train     : melatih satu eksperimen, mengujinya di test set, mencatat hasilnya di data/experiments.csv.
   evaluate  : menguji ulang model yang sudah dilatih, tanpa training.
5. fieldtest : membandingkan deteksi model dengan tanda manual pada foto jalan dari luar dataset.

Cara pakai:
  python trainer.py prepare   <dataset_asli> <dataset_bersih>
  python trainer.py mask      <dataset_bersih> <dataset_tertutup>
  python trainer.py frames    <label.json> <folder_frame> <folder_keluaran> [kamera,kamera] [truk]
  python trainer.py train     <nama> <bobot_awal> <dataset.yaml> <augmentation> [epoch] [batch] [image_size]
  python trainer.py evaluate  <nama> <best.pt> <bobot_awal> <dataset.yaml> <augmentation> <epoch> <menit>
  python trainer.py fieldtest <model.pt> <folder_foto> [image_size] [confidence]
Contoh:  python trainer.py train E3_n_clean_photometric yolo26n.pt data/dataset.yaml photometric
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
from ultralytics import RTDETR, YOLO

HERE = Path(__file__).parent
CLASS_NAMES = ["bus", "car", "van"]
DETECTOR = str(HERE / "models" / "yolo26m_coco.pt")   # YOLO26m pretrained COCO: hanya untuk mencari kendaraan tanpa label, bukan model akhir
CAR_AND_BUS = [2, 5]  # nomor class car dan bus di COCO
GRAY = (114, 114, 114)

# ====================================================================================================
# 1. PREPARE: label polygon menjadi bounding box, image kembaran dibuang
# ====================================================================================================


def original_name(image):
    """Nama file sebelum diunggah ke Roboflow.

    Roboflow menamai salinan dari satu foto 'namaasli.rf.<kode acak>.jpg',
    jadi gambar dengan nama asli yang sama adalah kembaran.
    """
    return image.name.split(".rf.")[0]


def inside_image(value):
    """Koordinat dijaga di antara 0 dan 1, yaitu tetap di dalam gambar."""
    return min(max(float(value), 0.0), 1.0)


def to_box(line):
    """Ubah satu baris label menjadi kotak: kelas x_tengah y_tengah lebar tinggi."""
    values = line.split()
    if len(values) == 5:  # sudah berbentuk kotak
        return line
    xs = [inside_image(v) for v in values[1::2]]  # poligon: kelas x1 y1 x2 y2 ...
    ys = [inside_image(v) for v in values[2::2]]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    return f"{values[0]} {min(xs) + width / 2:.6f} {min(ys) + height / 2:.6f} {width:.6f} {height:.6f}"


def copy_split(source, target, split, skip):
    """Salin satu split, lewati gambar yang nama aslinya ada di 'skip'.

    Mengembalikan kumpulan nama asli yang ikut disalin.
    """
    (target / split / "images").mkdir(parents=True)
    (target / split / "labels").mkdir(parents=True)
    kept = set()
    copied = 0
    for image in sorted((source / split / "images").iterdir()):
        if original_name(image) in skip:
            continue
        label = source / split / "labels" / (image.stem + ".txt")
        boxes = [to_box(line) for line in label.read_text().splitlines() if line.strip()]
        shutil.copy(image, target / split / "images" / image.name)
        (target / split / "labels" / label.name).write_text("\n".join(boxes))
        kept.add(original_name(image))
        copied += 1
    print(f"{split}: {copied} gambar disalin")
    return kept


def write_yaml(folder):
    """Tulis dataset.yaml, file yang dibaca Ultralytics untuk menemukan data."""
    names = ", ".join(f"{number}: {name}" for number, name in enumerate(CLASS_NAMES))
    (folder / "dataset.yaml").write_text(
        f"path: {folder.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        f"names: {{{names}}}\n"
    )


def prepare(source, target):
    source, target = Path(source), Path(target)
    in_test = copy_split(source, target, "test", skip=set())  # data uji tidak disentuh
    in_valid = copy_split(source, target, "valid", skip=in_test)
    copy_split(source, target, "train", skip=in_test | in_valid)
    write_yaml(source)
    write_yaml(target)


# ====================================================================================================
# 2. MASK: menutup kendaraan yang tidak diberi label di data train
# Masalah: banyak image train berisi kendaraan tanpa label. Saat training, model diajari bahwa kendaraan itu
# "bukan apa-apa", sehingga ia belajar mengabaikan kendaraan. Solusi: model pretrained COCO mencari car dan bus;
# yang belum berlabel ditutup kotak abu-abu. Data validation dan test set tidak disentuh.
# ====================================================================================================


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


def mask_unlabeled_vehicles(image, boxes, detector):
    """Tutup kendaraan yang tidak diberi kotak. Mengembalikan jumlah yang ditutup. Truk tidak dicari, jadi tetap terlihat."""
    found = detector.predict(image, classes=CAR_AND_BUS, conf=0.5, imgsz=1280, verbose=False)[0].boxes.xyxy.tolist()
    unlabeled = [box for box in found if is_unlabeled(box, boxes)]
    for left, top, right, bottom in unlabeled:
        cv2.rectangle(image, (int(left), int(top)), (int(right), int(bottom)), GRAY, thickness=-1)
    return len(unlabeled)


def mask(source, target):
    source, target = Path(source), Path(target)
    shutil.copytree(source / "valid", target / "valid")  # validasi dan uji disalin apa adanya
    shutil.copytree(source / "test", target / "test")
    shutil.copytree(source / "train" / "labels", target / "train" / "labels")
    (target / "train" / "images").mkdir()

    detector = YOLO(DETECTOR)
    masked_images = masked_vehicles = 0
    files = sorted((source / "train" / "images").iterdir())
    for number, image_file in enumerate(files):
        if number % 500 == 0:
            print(f"  {number / len(files):4.0%} · {number} dari {len(files)} gambar diperiksa", flush=True)
        image = cv2.imread(str(image_file))
        height, width = image.shape[:2]
        labels = read_labels(source / "train" / "labels" / (image_file.stem + ".txt"), width, height)
        masked = mask_unlabeled_vehicles(image, labels, detector)
        if masked:
            cv2.imwrite(str(target / "train" / "images" / image_file.name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            masked_images += 1
            masked_vehicles += masked
        else:
            shutil.copy(image_file, target / "train" / "images" / image_file.name)

    write_yaml(target)
    print(f"{masked_vehicles} kendaraan tanpa label ditutup, di {masked_images} gambar")


# ====================================================================================================
# 3. FRAMES: frame CCTV yang dilabeli sendiri menjadi data train tambahan (domain adaptation)
# Masalah: dataset hampir tidak punya contoh bus dan van dari sudut CCTV, sehingga model menyebutnya car.
# Solusi: frame dari kamera tujuan dilabeli sendiri (human-in-the-loop) lalu ditambahkan ke data train.
# E11: Cawang dan Cikupa (22 November). E12: ditambah Cimanggis (22 November); uji memakai rekaman Cimanggis hari lain.
# Parkiran tidak dipakai melatih, supaya tetap menjadi kamera yang belum pernah dilihat model.
# Contoh E12:  python trainer.py frames label_reiner_cimanggis_24nov.json frames dataset_cimanggis/train cimanggis
# Contoh E13:  ... cimanggis truk   (kotak "truk" ditulis sebagai class 3, truck; tanpa "truk", kotak truk dibuang)
# ====================================================================================================

TRAIN_CAMERAS = "cawang,cikupa"   # bawaan E11; E12 memberi "cimanggis"
CLASS_NUMBER = {"bus": 0, "car": 1, "van": 2}  # "truk" tidak punya nomor: sengaja tidak dilabeli (E11, E12)
CLASS_NUMBER_TRUK = {"bus": 0, "car": 1, "van": 2, "truk": 3}  # E13: truk menjadi class ke-4 (truck)
REPEAT = 3  # tiap gambar disalin 3 kali, supaya tidak tenggelam di antara 8.483 gambar lama


def to_pixels(items, width, height):
    """Ubah kotak 0 sampai 1 dari alat label menjadi (class, kotak piksel)."""
    return [(item["k"], (item["b"][0] * width, item["b"][1] * height, item["b"][2] * width, item["b"][3] * height))
            for item in items]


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


def add_frames(label_json, frames, target, cameras=TRAIN_CAMERAS, truk=""):
    answers, frames, target = json.load(open(label_json)), Path(frames), Path(target)
    (target / "images").mkdir(parents=True)
    (target / "labels").mkdir()
    cameras = tuple(cameras.split(","))
    numbers = CLASS_NUMBER_TRUK if truk == "truk" else CLASS_NUMBER
    detector = YOLO(DETECTOR)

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
    return count


# ====================================================================================================
# 4. TRAIN: melatih satu eksperimen, mengujinya di test set, lalu mencatat hasilnya
# ====================================================================================================

RUNS = str(HERE / "runs")
RESULTS = HERE / "data" / "experiments.csv"
# Proses pemuat data. Validasi memakai dua kali angka ini, dan tiap proses memesan ±3 GB memori
# virtual di Windows. Dengan 8 atau 4, PC kehabisan memori virtual saat validasi (E8, E9).
WORKERS = 1

# Tiga cara augmentation yang dibandingkan.
NO_GEOMETRY = dict(translate=0.0, scale=0.0, fliplr=0.0, mosaic=0.0)
AUGMENTATION = {
    "default": {},  # bawaan Ultralytics: warna + geser, skala, balik horizontal, mosaic
    "photometric": NO_GEOMETRY,  # hanya warna dan cahaya (saran soal)
    "none": dict(NO_GEOMETRY, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0),  # tanpa augmentation
}


def load_model(path):
    """RT-DETR dan YOLO memakai kelas pemuat yang berbeda di Ultralytics."""
    return RTDETR(path) if "rtdetr" in str(path).lower() else YOLO(path)


def test_and_log(name, best_path, weights, data, augmentation, epochs, minutes):
    """Uji bobot terbaik di data uji, lalu catat satu baris hasil ke experiments.csv."""
    # Data uji tidak pernah dilihat saat training.
    test = load_model(best_path).val(data=data, split="test", workers=WORKERS, project=RUNS, name=name + "_test", exist_ok=True)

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


def train(name, weights, data, augmentation, epochs=30, batch=16, image_size=640):
    start = time.time()

    # Latih. Bobot terbaik dipilih otomatis dari data validasi.
    model = load_model(weights)
    model.train(data=data, epochs=int(epochs), imgsz=int(image_size), batch=int(batch), seed=0, workers=WORKERS,
                project=RUNS, name=name, exist_ok=True, **AUGMENTATION[augmentation])

    minutes = round((time.time() - start) / 60, 1)
    test_and_log(name, model.trainer.best, weights, data, augmentation, epochs, minutes)


# ====================================================================================================
# 5. FIELDTEST: membandingkan deteksi model dengan tanda manual pada foto jalan sungguhan
# Tiap kendaraan di foto ditandai manusia dengan satu titik. Sebuah deteksi dihitung "ketemu" bila kotaknya
# memuat titik yang belum terpakai.
# ====================================================================================================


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
        boxes = [b for b in boxes if b[4] in CLASS_NAMES]  # truck (E13) tidak ada di kunci jawaban, jadi diabaikan
        for key, value in match(boxes, points).items():
            total[key] += value
    marked = total["benar"] + total["salah_jenis"] + total["terlewat"]
    total["ketemu_persen"] = round(100 * (total["benar"] + total["salah_jenis"]) / marked, 1)
    return total


STEPS = {"prepare": prepare, "mask": mask, "frames": add_frames, "train": train, "evaluate": test_and_log, "fieldtest": field_test}

if __name__ == "__main__":  # wajib di Windows, karena pemuat data memakai banyak proses
    step, *arguments = sys.argv[1:]
    result = STEPS[step](*arguments)
    if result is not None:
        print(result)
