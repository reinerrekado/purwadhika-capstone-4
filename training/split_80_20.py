"""Split ulang train:test 80:20 tanpa validation, dari dataset mentah.

Satu kelompok = satu foto beserta semua salinan dan kembarannya
(nama asli sama, atau isi gambarnya mirip termasuk versi flip).
Satu kelompok selalu masuk ke sisi yang sama, supaya test tidak bocor.
Cara pakai: python split_80_20.py <dataset_mentah> <folder_baru>
"""
import collections
import csv
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SOURCE, TARGET = Path(sys.argv[1]), Path(sys.argv[2])
NAMES = ["bus", "car", "van"]
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def to_box(line):
    """Label polygon diubah ke bounding box (sama dengan prepare_data.py)."""
    v = line.split()
    if len(v) == 5:
        return line.strip()
    xs = [min(max(float(x), 0.0), 1.0) for x in v[1::2]]
    ys = [min(max(float(y), 0.0), 1.0) for y in v[2::2]]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    return f"{v[0]} {min(xs) + w / 2:.6f} {min(ys) + h / 2:.6f} {w:.6f} {h:.6f}"


def dhash(image):
    a = np.asarray(image.convert("L").resize((17, 16)), dtype=float)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


# 1. Baca semua image dari ketiga split bawaan.
items = []
for split in ["train", "valid", "test"]:
    for img in sorted((SOURCE / split / "images").iterdir()):
        lab = SOURCE / split / "labels" / (img.stem + ".txt")
        lines = [to_box(l) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        im = Image.open(img)
        items.append(dict(img=img, lines=lines, origin=split, name=img.name.split(".rf.")[0],
                          h=dhash(im), hm=dhash(ImageOps.mirror(im))))
print("image dibaca:", len(items))

# 2. Kelompokkan: nama asli sama ATAU isi mirip (jarak hash <= 10 dari 256 bit).
parent = list(range(len(items)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


first = {}
for i, it in enumerate(items):
    if it["name"] in first:
        parent[find(i)] = find(first[it["name"]])
    else:
        first[it["name"]] = i
H = np.array([it["h"] for it in items])
HM = np.array([it["hm"] for it in items])
for s in range(0, len(items), 128):
    a = H[s:s + 128, None, :]
    d = np.minimum(POPCOUNT[a ^ H[None]].sum(2, dtype=np.int32), POPCOUNT[a ^ HM[None]].sum(2, dtype=np.int32))
    for i, j in zip(*np.where(d <= 10)):
        if s + i < j:
            parent[find(s + i)] = find(int(j))
groups = collections.defaultdict(list)
for i in range(len(items)):
    groups[find(i)].append(i)
groups = list(groups.values())
print("foto asli (nama):", len(first), "| kelompok:", len(groups), "| kelompok terbesar:", max(map(len, groups)), "image")


def count(ids):
    c = collections.Counter(NAMES[int(l.split()[0])] for i in ids for l in items[i]["lines"])
    return c


# 3. Pilih 20% image untuk test; dari 500 acakan, ambil yang proporsi class-nya paling mirip keseluruhan.
total = count(range(len(items)))
share = {k: total[k] / sum(total.values()) for k in NAMES}
best = None
for seed in range(500):
    order = groups[:]
    random.Random(seed).shuffle(order)
    test, n = [], 0
    for g in order:
        if n >= 0.2 * len(items):
            break
        test.append(g)
        n += len(g)
    c = count([i for g in test for i in g])
    err = sum(abs(c[k] / sum(c.values()) - share[k]) for k in NAMES)
    if best is None or err < best[0]:
        best = (err, seed, test)
_, seed, test_groups = best
test_ids = {i for g in test_groups for i in g}

# 4. Tulis folder baru.
for i, it in enumerate(items):
    split = "test" if i in test_ids else "train"
    (TARGET / split / "images").mkdir(parents=True, exist_ok=True)
    (TARGET / split / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(it["img"], TARGET / split / "images" / it["img"].name)
    (TARGET / split / "labels" / (it["img"].stem + ".txt")).write_text("\n".join(it["lines"]) + "\n" if it["lines"] else "")
# Ultralytics mewajibkan kunci 'val'; training memakai val=False, jadi test tidak dipakai memilih epoch.
(TARGET / "dataset.yaml").write_text(
    f"path: {TARGET.as_posix()}\ntrain: train/images\nval: test/images\ntest: test/images\n"
    "names: {0: bus, 1: car, 2: van}\n")
with open(TARGET / "split.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "split", "split_bawaan", "kelompok"])
    for gi, g in enumerate(groups):
        for i in g:
            w.writerow([items[i]["img"].name, "test" if i in test_ids else "train", items[i]["origin"], gi])

# 5. Ringkasan.
print("seed terpilih:", seed)
for split, ids in [("train", [i for i in range(len(items)) if i not in test_ids]), ("test", sorted(test_ids))]:
    c = count(ids)
    b = sum(c.values())
    ng = len(test_groups) if split == "test" else len(groups) - len(test_groups)
    na = len({items[i]["name"] for i in ids})
    print(f"{split}: image {len(ids)} ({100 * len(ids) / len(items):.1f}%) | kelompok {ng} ({100 * ng / len(groups):.1f}%) "
          f"| foto asli {na} | box {b} ({100 * b / sum(total.values()):.1f}%) | "
          + " ".join(f"{k} {c[k]} ({100 * c[k] / b:.1f}%)" for k in NAMES))
print("asal image test:", dict(collections.Counter(items[i]["origin"] for i in test_ids)))
