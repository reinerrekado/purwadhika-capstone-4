"""Lalins, bagian aplikasi Streamlit: menghitung kendaraan (car, van, bus) dari rekaman kamera.

Jalankan:  streamlit run app.py
Isi berkas ini, berurutan:
1. Tampilan umum    : judul, logo, gaya.
2. Potongan tampilan: format angka, tabel, kartu arah, yang dipakai lebih dari satu halaman.
3. Halaman Pantau   : laporan dari rekaman yang sudah diproses di PC.
4. Halaman Coba     : model bekerja langsung di server, pada foto contoh dan video contoh.
5. Halaman Kinerja model: kenapa E12 dipilih, dengan angka training, test set, field test, dan uji CCTV.
6. Navigasi.
Semua pekerjaan model (inference, tracking, rumus) ada di main.py; berkas ini hanya menampilkannya.
"""
import base64
import json
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

import main

# ====================================================================================================
# 1. TAMPILAN UMUM
# ====================================================================================================

st.set_page_config(page_title="Lalins", page_icon="aset/lalins-mark.svg", layout="wide")
st.logo("aset/lalins-lockup.svg", size="large", icon_image="aset/lalins-mark.svg")
st.html(f"<style>{Path('aset/gaya.css').read_text()}</style>")      # bentuk elemen dari design system Lalins


# ====================================================================================================
# 2. POTONGAN TAMPILAN yang dipakai lebih dari satu halaman
# ====================================================================================================

def number(value, decimals=0):
    """Format angka Indonesia: titik ribuan, koma desimal."""
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def rupiah(value):
    return "Rp" + number(value)


def table(df):
    """Tabel bergaya Lalins: tanpa kotak, hanya garis antarbaris (kelas ll-table di aset/gaya.css)."""
    st.html(f'<div class="ll-scroll">{df.to_html(index=False, classes="ll-table", border=0, escape=False)}</div>')


def direction_card(name, arrow, counts, seconds, lanes, capacity, flow, smp, dj, status):
    """Kartu arah: pil status, arus per jam, meter derajat kejenuhan (garis hitam = batas 0,85), dan rincian."""
    good = status == "Masih baik"
    detail = ", ".join(f"{v} {k}" for k, v in counts.items() if v) or "0"
    st.html(f"""<div class="ll-dir">
      <div class="ll-dir-head"><p class="ll-dir-name">{arrow} {name}</p><span class="ll-pill ll-pill-{'baik' if good else 'peringatan'}">{status}</span></div>
      <div><p class="ll-label">Arus</p><p class="ll-value">{number(flow)} <small>kend/jam</small></p></div>
      <div class="ll-meter {'' if good else 'll-meter-peringatan'}"><i style="width:{min(dj, 1) * 100:.0f}%"></i></div>
      <div class="ll-meter-note"><span>Derajat kejenuhan {number(dj, 2)}</span><span>batas 0,85</span></div>
      <div class="ll-facts"><div><span>Melintas dalam {number(seconds)} detik</span><b>{detail}</b></div>
        <div><span>Arus setara</span><b>{number(smp)} SMP/jam</b></div><div><span>Kapasitas ({lanes} lajur)</span><b>{number(lanes * capacity)} SMP/jam</b></div></div>
    </div>""")


# ====================================================================================================
# 3. HALAMAN PANTAU: hitungan kendaraan dibaca dari contoh/<kasus>.json; halaman ini hanya menghitung rumusnya
# ====================================================================================================

SOURCES = {
    "Ruas jalan": {"case": "ruas", "caption": "CCTV Cimanggis-Cibitung KM 54 · rekaman 24 November 2026, 10.17 WIB"},
    "GPO": {"case": "gpo", "caption": "Gerbang parkir ruko · rekaman HP 22 November 2026, 11.12 WIB"},
}


def pantau():
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    left.title("Pantau")
    with right:
        mode = st.pills("Mode", list(SOURCES), default="Ruas jalan", label_visibility="collapsed") or "Ruas jalan"

    source = SOURCES[mode]
    report = json.load(open(f"contoh/{source['case']}.json"))
    seconds, counts = report["seconds"], report["counts"]
    st.caption(f"{source['caption']} · {number(seconds)} detik · **rekaman, bukan siaran langsung**")
    settings = (f"Diproses di PC dengan main.py: model {report['model']} · image size {report['imgsz']} · confidence threshold "
                f"{number(report['conf'], 2)} · frame sampling 1 dari {report['stride']} · counting line di {report['line']:.0%} tinggi frame"
                f"{' · di atas garis tipis (zona hitung) kotak tidak digambar, karena di sana kendaraan terlalu kecil dan class-nya sering salah' if mode == 'Ruas jalan' else ''}. "
                + ("Di dua potongan 60 detik rekaman tol yang dihitung manual, model menghitung 54 dari 54 kendaraan (pagi) dan 74 dari 78 (sore, tanpa motor)."
                   if mode == "Ruas jalan" else "Belum dibandingkan dengan hitungan manual."))

    if mode == "GPO":
        entered = counts["Masuk"]
        video, side = st.columns([1, 2])
        with side:
            k1, k2, k3 = st.columns(3)
            with st.container(key="ubin_tarif"):
                st.markdown("**Tarif per kendaraan (Rp)**")
                cols = st.columns(len(main.TARIF_DEFAULT))
                tarif = {name: cols[n].number_input(name.capitalize(), value=value, step=5000, min_value=0)
                         for n, (name, value) in enumerate(main.TARIF_DEFAULT.items())}
                st.caption("Estimasi pendapatan = jumlah masuk tiap class × tarifnya. Tarif bawaan: contoh tiket masuk kawasan; non class disamakan dengan bus (asumsi).")
            k1.metric("Kendaraan masuk", sum(entered.values()), border=True)
            k2.metric("Kendaraan keluar", sum(counts["Keluar"].values()), border=True)
            k3.metric("Estimasi pendapatan", rupiah(main.revenue(entered, tarif)), border=True)
            rows = pd.DataFrame([{"Class": name, "Masuk": entered[name], "Tarif": rupiah(tarif[name]), "Subtotal": rupiah(entered[name] * tarif[name])}
                                 for name in entered])
            with st.container(key="ubin_laporan"):
                a, b = st.columns([3, 1], vertical_alignment="center")
                a.markdown("**Laporan**")
                b.download_button("Unduh CSV", rows.to_csv(index=False), "lalins_gpo.csv", type="primary", width="stretch")
                table(rows)
        with video, st.container(key="ubin_video"):
            st.video("contoh/gpo_pantau.mp4")
        st.caption(settings)
        return

    # Mode Ruas jalan
    kpi = st.columns(4)
    video, side = st.columns([2, 1])
    with video:
        with st.container(key="ubin_video"):
            st.video("contoh/ruas_pantau.mp4")
        with st.container(key="ubin_kapasitas"):
            st.markdown("**Kapasitas ruas**")
            a, b, c = st.columns(3)
            ways = list(counts)
            lanes = {ways[0]: a.number_input(f"Lajur {ways[0]}", 1, 6, 3), ways[1]: b.number_input(f"Lajur {ways[1]}", 1, 6, 3)}
            capacity = c.number_input("Kapasitas per lajur (SMP/jam)", 500, 3000, 1700, step=50)

    rows = []
    with side:
        for way, arrow in zip(counts, ["↑", "↓"]):
            flow = main.flow_per_hour(sum(counts[way].values()), seconds)
            smp = main.equivalent_flow(counts[way], seconds)
            dj = main.saturation(smp, lanes[way], capacity)
            status = main.status(dj)
            direction_card(way, arrow, counts[way], seconds, lanes[way], capacity, flow, smp, dj, status)
            rows.append({"Arah": way, **{k.capitalize(): v for k, v in counts[way].items()}, "Melintas": sum(counts[way].values()),
                         "Arus (kend/jam)": number(flow), "Arus setara (SMP/jam)": number(smp), "Derajat kejenuhan": number(dj, 2), "Status": status,
                         "_flow": flow, "_dj": dj})
        st.caption("Garis hitam pada meter adalah batas 0,85. Derajat kejenuhan = arus setara ÷ kapasitas. Sumber: PKJI 2023. "
                   "Bobot (EMP): car dan van 1,0; bus dan non class 1,3 (kendaraan sedang menurut PKJI; pikap sebenarnya 1,0).")

    busiest = max(rows, key=lambda r: r["_flow"])
    kpi[0].metric("Kendaraan melintas", sum(r["Melintas"] for r in rows), border=True)
    kpi[1].metric("Arah teramai", busiest["Arah"].replace("Arah ", ""), border=True)
    kpi[2].metric("Derajat kejenuhan tertinggi", number(max(r["_dj"] for r in rows), 2), border=True)
    kpi[3].metric("Durasi pengamatan", f"{number(seconds)} detik", border=True)

    report_table = pd.DataFrame(rows).drop(columns=["_flow", "_dj"])
    with st.container(key="ubin_laporan"):
        a, b = st.columns([5, 1], vertical_alignment="center")
        a.markdown("**Laporan**")
        b.download_button("Unduh CSV", report_table.to_csv(index=False), "lalins_ruas.csv", type="primary", width="stretch")
        table(report_table)
    st.caption(settings)


# ====================================================================================================
# 4. HALAMAN COBA: model bekerja langsung di server, pada foto contoh dan video contoh 30 detik
# ====================================================================================================

SAMPLES = {"Tol": "ruas", "Parkir": "gpo"}


@st.cache_resource
def get_model():
    """Model dimuat sekali dan dipakai ulang untuk semua foto."""
    return main.load_model()


def show_frame(slot, frame, longest=720):
    """Tampilkan satu frame. Gambar diperkecil lalu dikirim langsung di dalam pesan ke browser (base64),
    bukan sebagai berkas terpisah yang harus diunduh: saat server sibuk menjalankan model,
    unduhan terpisah terlambat dan gambar tidak berganti."""
    scale = longest / max(frame.shape[:2])
    small = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    data = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
    slot.html(f'<img src="data:image/jpeg;base64,{data}" style="width:100%;max-width:{small.shape[1]}px;border-radius:10px">')


def show_counts(counts):
    cols = st.columns(4)
    for col, name in zip(cols, main.CLASSES):
        col.metric(name.capitalize(), counts[name], border=True)
    cols[3].metric("Terlihat", sum(counts.values()), border=True)


def coba():
    st.title("Coba")
    st.caption("Di halaman ini model bekerja langsung di server Streamlit, tanpa GPU. Foto: satu inference. Video contoh: inference dan tracking tiap frame yang diambil.")

    settings, work = st.columns([1, 3])
    with work:
        source = st.pills("Sumber", ["Foto contoh", "Video contoh"], default="Foto contoh", label_visibility="collapsed") or "Foto contoh"
        case = st.pills("Kasus", list(SAMPLES), default="Tol", key=f"kasus_{source}") or "Tol"

    with settings, st.container(key="ubin_pengaturan"):
        st.markdown("**Pengaturan**")
        conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05, help="Bounding box dengan confidence di bawah angka ini dibuang.")
        # Bawaan image size: foto parkir 1280 (mobil tertutup sebagian ikut ditemukan); foto tol dan semua video 640
        # (di 1280 bus besar yang dekat bisa hilang; video 640 juga lebih cepat untuk ratusan frame)
        default_size = 1280 if (source, case) == ("Foto contoh", "Parkir") else 640
        imgsz = st.pills("Image size", [640, 1280], default=default_size, key=f"imgsz_{source}_{case}") or default_size
        st.caption("640: lebih cepat, lebih baik untuk kendaraan besar. 1280: untuk kendaraan kecil, jauh, atau tertutup sebagian. "
                   "Bawaan: foto parkir 1280, foto tol dan video 640.")

    with work:
        if source == "Foto contoh":
            image = cv2.imread(f"contoh/{SAMPLES[case]}.jpg")
            boxes = main.detect(get_model(), image, conf, imgsz)
            show_counts(main.count(boxes))
            with st.container(key="ubin_foto"):
                st.image(main.draw(image, boxes), channels="BGR", output_format="JPEG")
                st.caption(f"Foto contoh {case.lower()} · model E12 · image size {imgsz} · confidence threshold {number(conf, 2)}")

        else:
            key = SAMPLES[case]
            ways = main.SETTINGS[key]["ways"]
            st.caption(f"Video contoh 30 detik. Kendaraan dihitung saat titik {main.SETTINGS[key]['point']} bounding box-nya melintasi garis putih. "
                       "Car, van, bus dari model E12; non class (truk, pikap, truk boks; kotak putih) dari model YOLO26m pretrained COCO. "
                       f"Frame sampling 1 dari {main.SETTINGS[key]['stride']}."
                       + (" Di atas garis tipis (zona hitung) kotak tidak digambar: di sana kendaraan terlalu kecil dan class-nya sering salah." if main.SETTINGS[key]["zone"] else ""))
            if st.button(f"Jalankan video contoh {case.lower()}", type="primary"):
                progress = st.progress(0.0, text="Memulai")
                top = st.columns(2)
                metric_slots = [top[0].empty(), top[1].empty()]
                frame_slot = st.empty()
                start = shown = time.time()
                for frame, counts, second in main.run(f"contoh/{key}_30s.mp4", key, conf, imgsz, panel=False):
                    for slot, way in zip(metric_slots, ways):
                        with slot.container():   # total per arah, dan rinciannya per class, diperbarui tiap frame
                            st.metric(way, sum(counts[way].values()), border=True)
                            st.caption(" · ".join(f"{name} {n}" for name, n in counts[way].items()))
                    # Frame dikirim ke browser paling sering dua kali per detik. Kalau lebih sering, browser
                    # belum selesai memuat satu frame saat frame berikutnya datang, dan gambar tidak pernah muncul.
                    if time.time() - shown >= 0.5:
                        show_frame(frame_slot, frame)
                        shown = time.time()
                    progress.progress(min(second / 30, 1.0), text=f"Detik video {second:.0f} dari 30")
                show_frame(frame_slot, frame)    # frame terakhir
                progress.progress(1.0, text=f"Selesai dalam {time.time() - start:.0f} detik")
                rows = pd.DataFrame([{"Arah": way, **{k.capitalize(): v for k, v in counts[way].items()}, "Total": sum(counts[way].values())} for way in ways])
                with st.container(key="ubin_hasil_video"):
                    st.markdown("**Hitungan 30 detik**")
                    table(rows)


# ====================================================================================================
# 5. HALAMAN KINERJA MODEL: kenapa E12 dipilih, dengan angka dari training, test set, field test, dan uji CCTV
# ====================================================================================================

LIMITS = """
1. **Truk dan motor bukan class E12.** Di video, truk, pikap, dan truk boks dihitung sebagai non class oleh model kedua (YOLO26m pretrained COCO, class truck). Model kedua kadang menyebut van, minibus, atau bus sebagai truk: van dibiarkan menang, tetapi bus di video bisa tercatat non class (di potongan sore, model 0 bus, E12 saja 1 per arah). Motor tidak dihitung. Di foto, hanya E12: truk tidak dihitung, atau terhitung sebagai car. Di bagian jauh frame, truk sering berlabel bus, jadi video hanya menggambar kotak di zona hitung.
2. **Bus yang terlihat dari belakang sering terlewat.** Di video Cimanggis 22 November, E11 menghitung 1 dari 3 bus. E12 dilatih untuk itu, tetapi perbaikannya belum terbukti: rekaman uji 24 November tidak memuat bus yang menjauh.
3. **Hitungan video dibandingkan dengan hitungan manual di dua potongan 60 detik.** Pagi (Cimanggis 24 November): lewat 54 kendaraan, 19 di antaranya truk; model menghitung 54, E12 saja 38. Sore (25 November, potongan diundi): lewat 78 kendaraan tanpa 5 motor, 20 di antaranya truk; model menghitung 74, E12 saja 59. Model kedua dan aturannya dipilih di potongan pagi; potongan sore adalah ujinya. Dua potongan dan satu penghitung: temuan awal, bukan angka akurasi.
4. **Saat macet, hitungan tidak bisa dipercaya.** Kendaraan yang berhenti tidak melintasi garis.
5. **Di foto jalan padat, model menemukan sekitar 4 dari 10 kendaraan** (field test, uji di luar domain).
6. **Van dan car masih tertukar.** Di Cimanggis 24 November, 2 dari 15 van terbaca car dan 4 kendaraan bukan van disebut van. Di parkiran, Nissan Serena (van menurut aturan label kami) terhitung car.
7. **Bus diputuskan seri.** Aturan memilih yang ditetapkan sebelum uji meminta E12 lebih tepat untuk bus dan van. Untuk van terpenuhi; untuk bus seri (1 dari 1), dan di Cawang E12 sekali menyebut truk boks sebagai bus. E12 tetap dipakai atas keputusan pemilik proyek.
"""


def kinerja():
    st.title("Kinerja model")
    st.caption("Model terpilih: E12 (YOLO26n, dataset Purwadhika ditambah 105 frame CCTV yang dilabeli sendiri). Test set: 220 image yang sama untuk semua eksperimen.")

    experiments = pd.read_csv("data/experiments.csv")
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
        full = json.load(open("data/confusion_conf025.json"))["E12_n_plus_cimanggis"]
        names = ["bus", "car", "van"]
        matrix = [row[:3] for row in full[:3]]      # hanya tiga class; baris dan kolom background tidak ditampilkan
        missed, extra = int(sum(full[3][:3])), int(sum(row[3] for row in full[:3]))
        top = max(max(row) for row in matrix)
        cells = ""
        for i, row in enumerate(matrix):
            cells += f"<tr><th>prediksi {names[i]}</th>"
            for j, value in enumerate(row):
                alpha = max(value / top, 0.05)  # makin banyak, makin biru
                color = "#FFFFFF" if alpha > 0.5 else "#101A33"
                cells += f'<td style="background:rgba(21,87,214,{alpha:.2f});color:{color};text-align:center">{int(value)}</td>'
            cells += "</tr>"
        header = "".join(f"<th>asli {n}</th>" for n in names)
        st.html(f'<div class="ll-scroll"><table class="ll-table"><tr><th></th>{header}</tr>{cells}</table></div>')
        st.caption(f"Diagonal = benar (98 bus, 210 car, 53 van; E11: 93, 209, 55). Di luar diagonal = class tertukar. Tidak ditampilkan: {missed} kendaraan berlabel "
                   f"yang terlewat, dan {extra} deteksi di tempat tanpa label (sebagian adalah kendaraan sungguhan yang tidak diberi label di test set). "
                   "Dihitung pada confidence threshold 0,25.")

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
    st.markdown(LIMITS)


# ====================================================================================================
# 6. NAVIGASI
# ====================================================================================================

page = st.navigation([
    st.Page(pantau, title="Pantau", icon=":material/videocam:", default=True),
    st.Page(coba, title="Coba", icon=":material/play_circle:", url_path="coba"),
    st.Page(kinerja, title="Kinerja model", icon=":material/monitoring:", url_path="kinerja"),
])
st.sidebar.caption("Model E12 · YOLO26n, ditambah YOLO26m COCO untuk non class\n\nVideo: car, van, dan bus dari E12; truk, pikap, dan truk boks dihitung sebagai non class. Foto: E12 saja.")
page.run()
