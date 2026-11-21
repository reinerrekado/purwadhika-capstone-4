"""Menyiapkan data sebelum training.

1. Label poligon diubah menjadi kotak.
2. Gambar kembaran dibuang, supaya data uji tidak bocor ke data latih.

Cara pakai:  python prepare_data.py <folder_dataset_asli> <folder_dataset_bersih>
"""
import shutil
import sys
from pathlib import Path

CLASS_NAMES = ["bus", "car", "van"]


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


if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    in_test = copy_split(source, target, "test", skip=set())  # data uji tidak disentuh
    in_valid = copy_split(source, target, "valid", skip=in_test)
    copy_split(source, target, "train", skip=in_test | in_valid)
    write_yaml(source)
    write_yaml(target)
