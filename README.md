# Lalins

Lalins menghitung kendaraan (car, van, bus) dari rekaman kamera, lalu menyusun laporannya. Capstone Module 4, Purwadhika: object detection dengan YOLO dan aplikasi Streamlit.

- **Mode Ruas jalan** (petugas ruang pantau tol): berapa kendaraan lewat tiap arah, dan apakah ruas masih baik?
- **Mode GPO** (Gerbang Parkir Otomatis): berapa kendaraan masuk, dan berapa estimasi pendapatannya?

## Halaman aplikasi

| Halaman | Isi | Komputasi |
|---|---|---|
| Pantau | Video hasil rekaman penuh, hitungan per arah, arus dan status ruas atau estimasi pendapatan, unduh CSV | Hitungan dibaca dari berkas; hanya rumus yang dihitung |
| Coba | Satu foto contoh dan satu video contoh 30 detik per kasus (tol, parkir) | Model bekerja langsung di server (CPU) |
| Kinerja model | Sebelas eksperimen dan alasannya, kurva training, confusion matrix, field test, uji CCTV, batas | Tidak ada |

## Cara kerja

1. **Foto:** satu inference, lalu bounding box dihitung per class.
2. **Video:** inference tiap frame yang diambil (frame sampling), **tracking** (ByteTrack) memberi tiap kendaraan ID yang tetap, lalu **line crossing**: tiap ID dihitung satu kali saat titik acuan bounding box-nya melintasi counting line. Arah gerak menentukan arahnya.
3. **Analisis:**
   - Ruas jalan: arus = hitungan ÷ durasi × 3.600; arus setara = car × 1,0 + van × 1,0 + bus × 1,3 (SMP/jam); derajat kejenuhan = arus setara ÷ (jumlah lajur × kapasitas per lajur); di atas 0,85 berarti perlu penanganan. Sumber: Pedoman Kapasitas Jalan Indonesia (PKJI) 2023.
   - GPO: estimasi pendapatan = jumlah masuk tiap class × tarif. Tarif bawaan adalah contoh tarif flat masuk kawasan dan bisa diubah.

Rekaman penuh di halaman Pantau diproses lebih dulu di PC ber-GPU dengan kode yang sama (`vehicle/video.py`), karena Streamlit Community Cloud tidak punya GPU.

## Struktur repo

```
app.py                 navigasi dan tampilan umum
halaman/               pantau.py, coba.py, kinerja.py
vehicle/
  detect.py            load model, inference, hitung per class, gambar bounding box
  video.py             tracking, line crossing, video hasil
  analysis.py          arus, derajat kejenuhan, estimasi pendapatan
  ui.py                format angka, tabel, kartu arah
models/best.pt         model terpilih E11 (YOLO26n)
contoh/                video dan foto contoh, hitungan rekaman penuh
data/                  angka untuk halaman Kinerja model
aset/                  logo dan gaya tampilan
training/              fase offline: penyiapan data, training, evaluasi, experiments.csv
```

## Model

- **YOLO26n** (Ultralytics), fine-tuning 30 epoch pada dataset Vehicle (Roboflow Universe, CC BY 4.0; 9.725 image; class bus, car, van) ditambah 75 frame CCTV yang dilabeli sendiri.
- **Test set (220 image):** mAP50 0,871, mAP50-95 0,699.
- **Penyiapan data:** data leakage antarsplit dibuang, label polygon diubah menjadi bounding box, kendaraan tanpa label di train set ditutup (masking).
- Sebelas eksperimen dibandingkan (ukuran model, augmentation, masking, RT-DETR, image size, data tambahan). Alasan tiap langkah ada di halaman Kinerja model dan di `training/experiments.csv`.

## Batas

1. Truk dan motor tidak dihitung; keduanya bukan class di dataset.
2. Bus yang terlihat dari belakang sering terlewat.
3. Hitungan video belum dibandingkan dengan hitungan manual; laporan arus adalah estimasi.
4. Saat macet, kendaraan yang berhenti tidak melintasi garis, jadi arus terbaca rendah.
5. Di foto jalan padat, model menemukan kurang dari separuh kendaraan (field test 40,9%).

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Memproses rekaman penuh (di komputer ber-GPU):

```bash
python -m vehicle.video <video> <keluaran.mp4> <keluaran.json> <ruas|gpo>
```

Dataset dan rekaman asli tidak disertakan di repo karena ukurannya.
