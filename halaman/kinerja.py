"""Halaman Kinerja model: kenapa E12 dipilih, dengan angka dari training, test set, field test, dan uji CCTV."""
import json

import pandas as pd
import streamlit as st

from vehicle.ui import table

st.title("Kinerja model")
st.caption("Model terpilih: E12 (YOLO26n, dataset Purwadhika ditambah 105 frame CCTV yang dilabeli sendiri). Test set: 220 image yang sama untuk semua eksperimen.")

experiments = pd.read_csv("training/experiments.csv")
chosen = experiments[experiments["name"] == "E12_n_plus_cimanggis"].iloc[0]
k = st.columns(4)
k[0].metric("mAP50 di test set", f"{chosen['mAP50']:.3f}".replace(".", ","), border=True)
k[1].metric("mAP50-95", f"{chosen['mAP50-95']:.3f}".replace(".", ","), border=True)
k[2].metric("Frame CCTV dilabeli sendiri", 105, help="Label awal dari model, lalu diperiksa dan dibetulkan manusia (human-in-the-loop). Lihat bagian domain adaptation.", border=True)
k[3].metric("Eksperimen", len(experiments), border=True)

with st.container(key="ubin_perjalanan"):
    st.markdown(f"**{len(experiments)} eksperimen, tiap eksperimen menjawab satu pertanyaan**")
    table(pd.read_csv("data/perjalanan_eksperimen.csv"))
    st.caption("Harga yang dibayar E11 dan E12: di field test (foto jalan dari dekat, bukan CCTV) keduanya lebih rendah dari E7, 40,9% lawan 46,8%.")

with st.container(key="ubin_adaptasi"):
    st.markdown("**Domain adaptation: menyesuaikan model ke kamera tujuan**")
    st.markdown(
        "- **Domain shift.** Dataset Purwadhika kebanyakan berisi satu kendaraan dari dekat (rata-rata 2 kotak per gambar). "
        "CCTV tol melihat dari atas, padat, dan berisi kendaraan khas Indonesia. Model yang bagus di test set bisa melemah di CCTV.\n"
        "- **Domain adaptation.** Frame dari kamera tujuan dilabeli lalu ikut dilatih. E11: 75 frame (45 Cawang, 30 Cikupa, 22 November). "
        "E12: ditambah 30 frame Cimanggis (22 November), karena di kamera itu bus yang terlihat dari belakang terlewat.\n"
        "- **Temporal hold-out.** Model diuji di rekaman kamera yang sama pada hari lain: Cawang 23 November dan Cimanggis 24 November. "
        "Kamera sama, waktu berbeda, jadi data baru.")
    table(pd.DataFrame([
        {"Uji": "Cawang 23 November: bus terhitung sebagai bus", "E7": "0 dari 2", "E11": "2 dari 2", "E12": "2 dari 2, ditambah 1 truk boks"},
        {"Uji": "Cimanggis 24 November: van benar, dari 15 van", "E7": "–", "E11": "10, dengan 10 salah sebut van", "E12": "13, dengan 4 salah sebut van"},
        {"Uji": "Cimanggis 24 November: bus terhitung sebagai bus", "E7": "–", "E11": "1 dari 1", "E12": "1 dari 1"},
    ]))
    st.caption("Van dinilai buta: lembar kendaraan diberi nomor tanpa nama model, lalu ditandai manusia. Lembar hanya memuat kendaraan yang "
               "pernah disebut van oleh salah satu model, jadi 15 bukan jumlah semua van di video. Jumlah bus sangat sedikit (1-2 per rekaman): "
               "temuan awal, bukan bukti kuat. Bus yang menjauh, kelemahan yang dituju E12, tidak muncul di rekaman uji 24 November.")
    st.markdown("**Cara melabeli: human-in-the-loop.** Model memberi label awal (YOLO26m pretrained COCO; van dari E7), "
                "lalu tiap frame diperiksa dan dibetulkan manusia di alat label buatan sendiri. Pemeriksaan ini perlu: untuk 75 frame E11, label awal "
                "diubah di 65 frame (203 perubahan kotak); model umum hampir tidak mengenal van (2 kotak, menjadi 88) dan menyebut 10 truk sebagai bus. "
                "Untuk 30 frame Cimanggis E12: 16 frame diubah (31 perubahan); van 0 menjadi 6.")
    before, after = st.columns(2)
    before.image("data/label_awal_cawang.jpg", caption="Label awal dari model: car 30, van 0, bus 1")
    after.image("data/label_reiner_cawang.jpg", caption="Setelah diperiksa manusia: car 28, van 2, bus 3")
    st.markdown("**Aturan class: majority vote dicoba, tidak dipakai.** Satu kendaraan muncul di puluhan frame, dan class-nya bisa berganti. "
                "Yang dipakai: class pada frame saat kendaraan melintasi garis. Pembanding: class yang paling sering muncul selama dilacak (majority vote).")
    table(pd.DataFrame([
        {"Aturan class": "Saat melintasi garis (dipakai)", "E11: van benar / salah sebut": "10 / 10", "E12: van benar / salah sebut": "13 / 4"},
        {"Aturan class": "Majority vote", "E11: van benar / salah sebut": "3 / 3", "E12: van benar / salah sebut": "4 / 0"},
    ]))
    st.caption("Van yang jauh lebih sering terbaca car dan baru terbaca van saat dekat, jadi majority vote mengubah kebanyakan van menjadi car. "
               "Rekaman Cimanggis 24 November, 15 van di lembar periksa.")

left, right = st.columns(2)
with left, st.container(key="ubin_kurva"):
    st.markdown("**Kurva training E12**")
    curve = pd.read_csv("data/results_E12.csv").rename(columns=str.strip)
    loss = curve[["epoch", "train/box_loss", "val/box_loss"]].rename(columns={"train/box_loss": "train", "val/box_loss": "validation"})
    st.line_chart(loss, x="epoch", y=["train", "validation"], y_label="box loss", height=240)
    st.line_chart(curve.rename(columns={"metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50-95"}), x="epoch", y=["mAP50", "mAP50-95"],
                  y_label="validation", height=240)
    st.caption("Loss train turun terus; loss validation mendatar sejak sekitar epoch 23. Yang dipakai best.pt dari epoch 28 (mAP50 validation 0,863).")

with right, st.container(key="ubin_confusion"):
    st.markdown("**Confusion matrix E12 di test set**")
    matrix = json.load(open("data/confusion_conf025.json"))["E12_n_plus_cimanggis"]
    names = ["bus", "car", "van", "background"]
    top = max(max(row) for row in matrix)
    cells = ""
    for i, row in enumerate(matrix):
        cells += f"<tr><th>prediksi {names[i]}</th>"
        for j, value in enumerate(row):
            if i == j == 3:
                cells += "<td>–</td>"       # background lawan background tidak dihitung
                continue
            alpha = max(value / top, 0.05)  # makin banyak, makin biru
            color = "#FFFFFF" if alpha > 0.5 else "#101A33"
            cells += f'<td style="background:rgba(21,87,214,{alpha:.2f});color:{color};text-align:center">{int(value)}</td>'
        cells += "</tr>"
    header = "".join(f"<th>asli {n}</th>" for n in names)
    st.html(f'<div class="ll-scroll"><table class="ll-table"><tr><th></th>{header}</tr>{cells}</table></div>')
    st.caption("Diagonal = benar (98 bus, 210 car, 53 van; E11: 93, 209, 55). Baris background = terlewat. Kolom background = deteksi di tempat tanpa label; "
               "sebagian adalah kendaraan sungguhan yang tidak diberi label di test set. Dihitung pada confidence threshold 0,25.")

with st.container(key="ubin_lapangan"):
    st.markdown("**Field test: uji di luar domain (15 foto jalan, bukan CCTV; 171 kendaraan ditandai tangan)**")
    table(pd.read_csv("data/uji_lapangan.csv"))
    st.caption("Foto diambil dari Wikimedia Commons dan Pexels. Ditemukan = benar + salah class. E12 di image size 1280: 63 benar + 7 salah class "
               "dari 171 = 40,9%; yang class-nya benar 36,8%. Rata-rata 11,4 kendaraan per foto, berdempetan: jauh lebih padat dari dataset "
               "Purwadhika, jadi lebih dari separuh kendaraan terlewat. Di uji ini E7 lebih baik dari E11 dan E12. Baris E11 dan E12 diukur ulang "
               "di PC 24 November dalam satu run; pengukuran E11 sebelumnya di 640 memberi 39,8% (selisih 1 kendaraan).")

with st.container(key="ubin_cctv"):
    st.markdown("**Uji CCTV: video yang tidak berlabel, diperiksa per kendaraan**")
    table(pd.read_csv("data/uji_cctv.csv"))

with st.container(key="ubin_batas"):
    st.markdown("**Batas model**")
    st.markdown("""
1. **Truk dan motor bukan class E12.** Di video, truk, pikap, dan truk boks dihitung sebagai non class oleh model kedua (YOLO26m pretrained COCO, class truck). Model kedua kadang menyebut van, minibus, atau bus sebagai truk: van dibiarkan menang, tetapi bus di video bisa tercatat non class (di potongan sore, model 0 bus, E12 saja 1 per arah). Motor tidak dihitung. Di foto, hanya E12: truk tidak dihitung, atau terhitung sebagai car. Di bagian jauh frame, truk sering berlabel bus, jadi video hanya menggambar kotak di zona hitung.
2. **Bus yang terlihat dari belakang sering terlewat.** Di video Cimanggis 22 November, E11 menghitung 1 dari 3 bus. E12 dilatih untuk itu, tetapi perbaikannya belum terbukti: rekaman uji 24 November tidak memuat bus yang menjauh.
3. **Hitungan video dibandingkan dengan hitungan manual di dua potongan 60 detik.** Pagi (Cimanggis 24 November): lewat 54 kendaraan, 19 di antaranya truk; model menghitung 54, E12 saja 38. Sore (25 November, potongan diundi): lewat 78 kendaraan tanpa 5 motor, 20 di antaranya truk; model menghitung 74, E12 saja 59. Model kedua dan aturannya dipilih di potongan pagi; potongan sore adalah ujinya. Dua potongan dan satu penghitung: temuan awal, bukan angka akurasi.
4. **Saat macet, hitungan tidak bisa dipercaya.** Kendaraan yang berhenti tidak melintasi garis.
5. **Di foto jalan padat, model menemukan sekitar 4 dari 10 kendaraan** (field test, uji di luar domain).
6. **Van dan car masih tertukar.** Di Cimanggis 24 November, 2 dari 15 van terbaca car dan 4 kendaraan bukan van disebut van. Di parkiran, Nissan Serena (van menurut aturan label kami) terhitung car.
7. **Bus diputuskan seri.** Aturan memilih yang ditetapkan sebelum uji meminta E12 lebih tepat untuk bus dan van. Untuk van terpenuhi; untuk bus seri (1 dari 1), dan di Cawang E12 sekali menyebut truk boks sebagai bus. E12 tetap dipakai atas keputusan pemilik proyek.
""")
