# Lalins

Lalins menghitung kendaraan (car, van, bus) dari rekaman kamera, lalu menyusun laporannya. Capstone Module 4, Purwadhika: object detection dengan YOLO dan aplikasi Streamlit.

**Aplikasi:** https://purwadhika-capstone-4.streamlit.app/

- **Mode Ruas jalan** (petugas ruang pantau tol): berapa kendaraan lewat tiap arah, dan apakah ruas masih baik?
- **Mode GPO** (Gerbang Parkir Otomatis): berapa kendaraan masuk, dan berapa estimasi pendapatannya?

## Halaman aplikasi

| Halaman | Isi | Komputasi |
|---|---|---|
| Pantau | Video hasil rekaman penuh, hitungan per arah, arus dan status ruas atau estimasi pendapatan, unduh CSV | Hitungan dibaca dari berkas; hanya rumus yang dihitung |
| Coba | Satu foto contoh dan satu video contoh 30 detik per kasus (tol, parkir) | Model bekerja langsung di server (CPU) |
| Kinerja model | Tiga belas eksperimen dan alasannya, domain adaptation, kurva training, confusion matrix, field test, uji CCTV, batas | Tidak ada |

## Cara kerja

1. **Foto:** satu inference, lalu bounding box dihitung per class.
2. **Video:** inference tiap frame yang diambil (frame sampling), **tracking** (ByteTrack) memberi tiap kendaraan ID yang tetap, lalu **line crossing**: tiap ID dihitung satu kali saat titik acuan bounding box-nya melintasi counting line. Arah gerak menentukan arahnya. Di video ada model kedua, YOLO26m pretrained COCO, yang hanya mencari truk (class truck): kendaraan ini dihitung sebagai **non class**. Kendaraan yang dilihat dua model dihitung sekali; bila E12 menyebutnya van, van yang dipakai. Class yang dihitung adalah class pada frame saat kendaraan melintasi garis (majority vote pernah dicoba dan tidak dipakai; alasannya di halaman Kinerja model).
3. **Analisis:**
   - Ruas jalan: arus = hitungan ÷ durasi × 3.600; arus setara = car × 1,0 + van × 1,0 + bus × 1,3 + non class × 1,3 (SMP/jam); derajat kejenuhan = arus setara ÷ (jumlah lajur × kapasitas per lajur); di atas 0,85 berarti perlu penanganan. Sumber: Pedoman Kapasitas Jalan Indonesia (PKJI) 2023.
   - GPO: estimasi pendapatan = jumlah masuk tiap class × tarif. Tarif bawaan adalah contoh tarif flat masuk kawasan dan bisa diubah; non class disamakan dengan bus (asumsi).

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
models/best.pt         model terpilih E12 (YOLO26n)
models/yolo26m_coco.pt model kedua untuk non class di video (YOLO26m pretrained COCO, Ultralytics)
contoh/                video dan foto contoh, hitungan rekaman penuh
data/                  angka untuk halaman Kinerja model
aset/                  logo dan gaya tampilan
training/              fase offline: penyiapan data, training, evaluasi, experiments.csv
```

## Model

- **YOLO26n** (Ultralytics), fine-tuning 30 epoch pada dataset Purwadhika (dataset Vehicle dari Roboflow Universe, CC BY 4.0; 9.725 image; class bus, car, van) ditambah 105 frame CCTV yang dilabeli sendiri (E12).
- **Domain adaptation:** frame dari kamera tujuan dilabeli secara human-in-the-loop (label awal dari model, diperiksa dan dibetulkan manusia), lalu ikut dilatih: 75 frame Cawang dan Cikupa (E11), ditambah 30 frame Cimanggis (E12). Diuji dengan temporal hold-out: kamera sama, rekaman hari berbeda. Di Cimanggis 24 November, E12 benar untuk 13 dari 15 van (E11: 10) dengan 4 salah sebut van (E11: 10); bus seri.
- **Test set (220 image):** mAP50 0,881, mAP50-95 0,694.
- **Penyiapan data:** data leakage antarsplit dibuang, label polygon diubah menjadi bounding box, kendaraan tanpa label di train set ditutup (masking).
- Tiga belas eksperimen dibandingkan (ukuran model, augmentation, masking, RT-DETR, image size, data tambahan, class truck). Alasan tiap langkah ada di halaman Kinerja model dan di `training/experiments.csv`.

## Batas

1. Truk dan motor bukan class E12. Di video, truk, pikap, dan truk boks dihitung sebagai non class oleh model kedua (YOLO26m pretrained COCO, class truck). Model kedua kadang menyebut van, minibus, atau bus sebagai truk: van dibiarkan menang, tetapi bus di video bisa tercatat non class (di potongan sore, model 0 bus, E12 saja 1 per arah). Motor tidak dihitung. Di foto, hanya E12: truk tidak dihitung, atau terhitung sebagai car. Di bagian jauh frame, truk sering berlabel bus, jadi video hanya menggambar kotak di zona hitung.
2. Bus yang terlihat dari belakang sering terlewat.
3. Hitungan video dibandingkan dengan hitungan manual di dua potongan 60 detik. Pagi (Cimanggis 24 November): lewat 54 kendaraan, 19 di antaranya truk; model menghitung 54, E12 saja 38. Sore (25 November, potongan diundi): lewat 78 kendaraan tanpa 5 motor, 20 di antaranya truk; model menghitung 74, E12 saja 59. Model kedua dan aturannya dipilih di potongan pagi; potongan sore adalah ujinya. Dua potongan dan satu penghitung: temuan awal, bukan angka akurasi.
4. Saat macet, kendaraan yang berhenti tidak melintasi garis, jadi arus terbaca rendah.
5. Di foto jalan padat, model menemukan sekitar 4 dari 10 kendaraan (field test, uji di luar domain).
6. Van dan car masih tertukar: di Cimanggis 24 November 2 dari 15 van terbaca car dan 4 kendaraan bukan van disebut van; di parkiran Nissan Serena (van) terhitung car.
7. Bus: E12 dipilih walaupun untuk bus hanya seri dengan E11 (1 dari 1 di Cimanggis; di Cawang E12 sekali menyebut truk boks sebagai bus), padahal aturan memilih meminta bus juga lebih tepat.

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
