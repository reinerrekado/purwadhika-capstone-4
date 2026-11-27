# Lalins

Lalins menghitung kendaraan (car, van, bus) dari rekaman kamera, lalu menyusun laporannya. Capstone Module 4, Purwadhika: object detection dengan YOLO dan aplikasi Streamlit.

**Aplikasi:** https://purwadhika-capstone-4.streamlit.app/

## Cara membaca repo ini

Tiga file utama, dibaca berurutan, ditambah satu notebook untuk data:

| Urutan | Berkas | Isi |
|---|---|---|
| 1 | `eda.ipynb` | Exploratory data analysis: isi dataset, sebaran class, data leakage, kendaraan tanpa label |
| 2 | `trainer.py` | Dari dataset asli sampai model teruji: pipeline data, training, evaluasi, field test (dijalankan di PC ber-GPU) |
| 3 | `main.py` | Model dipakai: inference foto, tracking dan line crossing di video, rumus analisis |
| 4 | `app.py` | Aplikasi Streamlit: halaman Pantau, Coba, dan Kinerja model |

```
eda.ipynb              exploratory data analysis
trainer.py             pipeline data, training, evaluasi
main.py                foto, video, analisis
app.py                 aplikasi Streamlit
models/best.pt         model terpilih E12 (YOLO26n)
models/yolo26m_coco.pt model kedua untuk non class di video (YOLO26m pretrained COCO, Ultralytics)
contoh/                foto dan video contoh, hitungan rekaman penuh
data/                  hasil eksperimen (experiments.csv), kurva, confusion matrix, hasil uji
aset/                  logo dan gaya tampilan
```

## Case: dua pengguna, satu hitungan

| Mode | Pengguna | Pertanyaan | Rumus |
|---|---|---|---|
| Ruas jalan | petugas ruang pantau tol | Berapa kendaraan lewat tiap arah, dan apakah ruas masih baik? | arus setara ÷ kapasitas = derajat kejenuhan (PKJI 2023); di atas 0,85 perlu penanganan |
| GPO (Gerbang Parkir Otomatis) | pengelola parkir | Berapa kendaraan masuk, dan berapa estimasi pendapatannya? | jumlah masuk tiap class × tarif |

Soal meminta, minimal, jumlah kendaraan per class dari satu gambar. Tambahannya di sini: menghitung dari video (tracking dan line crossing), lalu mengubah hitungan menjadi laporan.

## Goal, metric, dan acceptance criteria

**Goal:** hitungan kendaraan per class yang cukup tepat untuk laporan arus atau pendapatan, pada kamera sungguhan, bukan hanya pada test set.

| Lapis | Metric | Data | Yang dijawab |
|---|---|---|---|
| 1 | mAP50, mAP50-95, precision, recall | test set, 220 image yang sama untuk semua eksperimen | Eksperimen mana yang lebih baik? |
| 2 | Field test: persen kendaraan yang ditemukan | 15 foto jalan dari luar dataset, 171 kendaraan ditandai tangan | Apakah model bekerja di luar domain? |
| 3 | Uji CCTV: class benar per kendaraan | rekaman kamera yang sama pada hari lain (temporal hold-out) | Apakah class-nya benar di kamera tujuan? |
| 4 | Hitungan manual | dua potongan 60 detik, dihitung manusia (`data/hitungan_manual.csv`) | Apakah hitungan video sama dengan yang sungguh lewat? |

**Acceptance criteria.** Tidak ada target angka mAP yang ditetapkan di awal; patokannya E2 (mAP50 0,902 pada dataset tanpa data leakage). Untuk tiap keputusan model, aturannya ditulis sebelum hasil uji dilihat:

- **E12 menggantikan E11** bila di rekaman baru bus dan van lebih tepat, dan mAP50 test set tidak turun lebih dari 3 poin. Hasil: van lebih tepat, bus seri. Aturan tidak terpenuhi penuh; E12 tetap dipakai atas keputusan pemilik proyek dan ditulis sebagai batas.
- **E13 (class truck)** harus lolos empat syarat. Hasil: gagal tiga, tidak dipakai.
- **Tambahan non class di video** dipakai bila, di kedua arah, selisih total dari hitungan manual lebih kecil daripada E12 saja dan selisih non class paling banyak 3. Hasil: lolos.

## Training (`trainer.py`)

Satu file, lima langkah, urutannya sama dengan urutan kerja:

```bash
python trainer.py prepare   <dataset_asli> <dataset_bersih>      # polygon menjadi bounding box, data leakage dibuang
python trainer.py mask      <dataset_bersih> <dataset_tertutup>  # kendaraan tanpa label di train set ditutup
python trainer.py frames    <label.json> <folder_frame> <keluaran> cimanggis   # frame CCTV berlabel sendiri (domain adaptation)
python trainer.py train     E12_n_plus_cimanggis yolo26n.pt <dataset.yaml> default 30 16 640
python trainer.py fieldtest models/best.pt <folder_foto> 1280 0.25
```

- **Model:** YOLO26n (Ultralytics), fine-tuning 30 epoch, image size 640, batch 16, pada dataset Purwadhika (dataset Vehicle dari Roboflow Universe, CC BY 4.0; 9.725 image) ditambah 105 frame CCTV yang dilabeli sendiri.
- **Augmentation:** soal menyarankan yang tidak mengubah geometri. Saran itu diuji: photometric saja memberi mAP50 0,848, default Ultralytics 0,902, tanpa augmentation 0,815. Karena itu default dipakai.
- **Tiga belas eksperimen** tercatat otomatis di `data/experiments.csv`, satu baris tiap `train`. Tiap eksperimen menjawab satu pertanyaan; alasannya ada di halaman Kinerja model.
- E12 dilatih saat langkah-langkah ini masih berupa enam skrip terpisah (lihat riwayat git, folder `training/`). Isi fungsinya dipindahkan ke `trainer.py` tanpa diubah.

## Cara kerja (`main.py`)

1. **Foto:** satu inference dengan model E12, lalu bounding box dihitung per class.
2. **Video:** inference tiap frame yang diambil (frame sampling), **tracking** (ByteTrack) memberi tiap kendaraan ID yang tetap, lalu **line crossing**: tiap ID dihitung satu kali saat melintasi counting line, dan arah geraknya menentukan arahnya. Model kedua (YOLO26m pretrained COCO) hanya mencari truk, yang dihitung sebagai **non class**.
3. **Analisis:** arus setara = car × 1,0 + van × 1,0 + bus × 1,3 + non class × 1,3 (SMP/jam); derajat kejenuhan = arus setara ÷ kapasitas, dan di atas 0,85 perlu penanganan (PKJI 2023). GPO: jumlah masuk tiap class × tarif.

Rekaman penuh di halaman Pantau diproses lebih dulu di PC ber-GPU dengan kode yang sama (`python main.py <video> <keluaran.mp4> <keluaran.json> <ruas|gpo>`), karena Streamlit Community Cloud tidak punya GPU.

## Aplikasi (`app.py`)

| Halaman | Isi | Komputasi |
|---|---|---|
| Pantau | Video hasil rekaman penuh, hitungan per arah, arus dan status ruas atau estimasi pendapatan, unduh CSV | Hitungan dibaca dari berkas; hanya rumus yang dihitung |
| Coba | Satu foto contoh dan satu video contoh 30 detik per kasus (tol, parkir); confidence threshold dan image size bisa diatur | Model bekerja langsung di server (CPU) |
| Kinerja model | Tiga belas eksperimen dan alasannya, domain adaptation, kurva training, confusion matrix, field test, uji CCTV, batas | Tidak ada |

## Hasil singkat

- **Test set (220 image):** mAP50 0,881, mAP50-95 0,694.
- **Field test (15 foto jalan dari luar dataset):** sekitar 4 dari 10 kendaraan ditemukan.
- **Hitungan manual, potongan uji 60 detik CCTV tol:** model menghitung 74 dari 78 kendaraan; E12 saja 59, karena truk bukan class di dataset.

## Batas

1. Truk dan motor bukan class E12. Di video, truk dihitung sebagai non class oleh model kedua; di foto, truk tidak dihitung atau terhitung car. Motor tidak dihitung.
2. Bus di video bisa tercatat non class, dan bus yang terlihat dari belakang sering terlewat.
3. Hitungan video baru dibandingkan dengan hitungan manual di dua potongan 60 detik oleh satu penghitung: temuan awal, bukan angka akurasi.
4. Saat macet, kendaraan yang berhenti tidak melintasi garis, jadi arus terbaca rendah.
5. Di foto jalan padat, model menemukan sekitar 4 dari 10 kendaraan.
6. Van dan car masih tertukar.
7. E12 dipilih walaupun untuk bus hanya seri dengan E11, padahal aturan memilih meminta bus juga lebih tepat.

Bukti tiap butir ada di halaman Kinerja model.

## Data dan lisensi

- **Sumber:** dataset Purwadhika adalah dataset "vehicle-detection" versi 1 di Roboflow Universe, diunggah seorang pengguna Roboflow: https://universe.roboflow.com/personal-project-kej16/vehicle-detection-vznzd-dkl8g/dataset/1
- **Lisensi:** CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- **Perubahan yang kami buat:** polygon diubah menjadi bounding box; salinan foto yang juga ada di test dibuang dari train dan valid (`prepare`); kendaraan tanpa label di train ditutup kotak abu-abu (`mask`); train ditambah 105 frame CCTV yang kami labeli sendiri (`frames`). Test set tidak diubah. Image dataset tidak disertakan di repo ini; contoh hasil masking ada di `data/contoh_masking.jpg`.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Dataset dan rekaman asli tidak disertakan di repo karena ukurannya. `eda.ipynb` sudah memuat outputnya; untuk menjalankannya ulang, unduh dataset ke `dataset/vehicle`, lalu jalankan `python trainer.py prepare dataset/vehicle dataset/vehicle_clean`.
