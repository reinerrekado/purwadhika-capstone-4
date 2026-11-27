"""Lalins, bagian aplikasi Streamlit: menghitung kendaraan (car, van, bus) dari rekaman kamera.

Jalankan:  streamlit run app.py
Isi berkas ini, berurutan:
1. Tampilan umum    : judul, logo, gaya.
2. Potongan tampilan: format angka, kalimat temuan, tabel, kartu arah, yang dipakai lebih dari satu halaman.
3. Halaman Pantau   : laporan dari rekaman yang sudah diproses di PC.
4. Halaman Coba     : model bekerja langsung di server, pada foto contoh dan video contoh.
5. Halaman Kinerja model: model card E12, dengan angka training, test set, field test, uji CCTV, dan hitungan manual.
6. Navigasi.
Semua pekerjaan model (inference, tracking, rumus) ada di main.py; berkas ini hanya menampilkannya.
"""
import base64
import json
import time
from pathlib import Path

import altair as alt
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

# Hasil hitungan manual dan uji E2 di CCTV (dua potongan 60 detik, bus Cawang), dipakai di halaman Pantau dan Kinerja model
TESTS = pd.read_csv("data/uji_e2.csv")


def tested(test, model):
    """Satu angka dari data/uji_e2.csv, mis. tested("Hitungan sore", "Manual") = 78. None bila model itu tidak diuji."""
    row = TESTS[TESTS["uji"].str.startswith(test) & (TESTS["model"] == model)]
    return int(row["total"].iloc[0]) if len(row) else None


# ====================================================================================================
# 2. POTONGAN TAMPILAN yang dipakai lebih dari satu halaman
# ====================================================================================================

def number(value, decimals=0):
    """Format angka Indonesia: titik ribuan, koma desimal."""
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def rupiah(value):
    return "Rp" + number(value)


def finding(slot, text):
    """Kalimat temuan di bawah judul halaman: hal terpenting yang ditunjukkan halaman itu, dihitung dari data."""
    slot.html(f'<p class="ll-temuan">{text}</p>')


def table(df, wide=False):
    """Tabel bergaya Lalins: tanpa kotak, hanya garis antarbaris (kelas ll-table di aset/gaya.css).
    wide=True untuk tabel berisi kalimat panjang: di layar HP tabel digeser ke samping, bukan dijepit."""
    classes = "ll-table ll-wide" if wide else "ll-table"
    st.html(f'<div class="ll-scroll">{df.to_html(index=False, classes=classes, border=0, escape=False)}</div>')


def facts(rows):
    """Daftar pendek label dan isi, satu baris per butir (dipakai di model card)."""
    st.html('<div class="ll-facts">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in rows.items()) + "</div>")


def direction_card(name, arrow, counts, seconds, lanes, capacity, flow, smp, dj, status):
    """Kartu arah: pil status, arus per jam, meter derajat kejenuhan (garis hitam = batas 0,85), dan rincian."""
    good = status == "Masih baik"
    detail = ", ".join(f"{v} {k}" for k, v in counts.items() if v) or "0"
    st.html(f"""<div class="ll-dir">
      <div class="ll-dir-head"><p class="ll-dir-name">{arrow} {name}</p><span class="ll-pill ll-pill-{'baik' if good else 'peringatan'}">{status}</span></div>
      <div><p class="ll-label">Arus, perkiraan dari {number(seconds)} detik rekaman</p><p class="ll-value">{number(flow)} <small>kend/jam</small></p></div>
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
    st.caption("Lalins menghitung car, van, dan bus yang melintas di rekaman kamera, lalu menyusun laporan arus ruas tol atau pendapatan "
               "gerbang parkir. Model bisa dicoba langsung di halaman Coba; buktinya ada di halaman Kinerja model.")
    headline = st.empty()       # kalimat temuan diisi setelah isian di halaman ini dibaca

    source = SOURCES[mode]
    report = json.load(open(f"contoh/{source['case']}.json"))
    seconds, counts = report["seconds"], report["counts"]
    st.caption(f"{source['caption']} · {number(seconds)} detik · **rekaman, bukan siaran langsung**")
    settings = (f"Diproses di PC dengan main.py: model E12 + YOLO26m pretrained COCO · image size {report['imgsz']} · confidence threshold "
                f"{number(report['conf'], 2)} · frame sampling 1 dari {report['stride']} · counting line di {report['line']:.0%} tinggi frame"
                f"{' · di atas garis tipis (zona hitung) bounding box tidak digambar, karena di sana kendaraan terlalu kecil dan class-nya sering salah' if mode == 'Ruas jalan' else ''}. "
                + (f"Di potongan uji 60 detik (sore 25 November) yang dihitung manual, model menghitung {tested('Hitungan sore', 'E12 + YOLO26m')} "
                   f"dari {tested('Hitungan sore', 'Manual')} kendaraan (tanpa motor); potongan pagi dipakai memilih model kedua dan aturannya."
                   if mode == "Ruas jalan" else "Belum dibandingkan dengan hitungan manual."))

    if mode == "GPO":
        entered = counts["Masuk"]
        video, side = st.columns([1, 2])
        with side:
            k1, k2, k3 = st.columns(3)
            with st.container(key="ubin_tarif"):
                st.markdown("**Tarif per kendaraan (Rp)**")
                cols = st.columns(len(main.TARIF_DEFAULT))
                tarif = {name: cols[n].number_input(name, value=value, step=5000, min_value=0)
                         for n, (name, value) in enumerate(main.TARIF_DEFAULT.items())}
                st.caption("Estimasi pendapatan = jumlah masuk tiap class × tarifnya. Tarif bawaan: contoh tiket masuk kawasan; non class disamakan dengan bus (asumsi).")
            income = main.revenue(entered, tarif)
            k1.metric("Kendaraan masuk", sum(entered.values()), border=True)
            k2.metric("Kendaraan keluar", sum(counts["Keluar"].values()), border=True)
            k3.metric("Estimasi pendapatan", rupiah(income), border=True)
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
        finding(headline, f"Dalam {number(seconds)} detik rekaman gerbang, {sum(entered.values())} kendaraan masuk dan "
                          f"{sum(counts['Keluar'].values())} keluar; estimasi pendapatan {rupiah(income)} dengan tarif yang diisi.")
        return

    # Mode Ruas jalan
    kpi = st.container(key="dua_kpi").columns(4)      # di HP: dua kartu per baris (aset/gaya.css)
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
            st.caption("Derajat kejenuhan = arus setara ÷ kapasitas (PKJI 2023). Bobot (EMP): car dan van 1,0; bus dan non class 1,3 "
                       "(kendaraan sedang menurut PKJI; pikap sebenarnya 1,0). Bawaan 1.700 SMP/jam per lajur adalah kapasitas dasar "
                       "jalan perkotaan di PKJI 2023; angka untuk jalan tol belum dicek.")

    rows = []
    with side:
        for way, arrow in zip(counts, ["↑", "↓"]):
            flow = main.flow_per_hour(sum(counts[way].values()), seconds)
            smp = main.equivalent_flow(counts[way], seconds)
            dj = main.saturation(smp, lanes[way], capacity)
            status = main.status(dj)
            direction_card(way, arrow, counts[way], seconds, lanes[way], capacity, flow, smp, dj, status)
            rows.append({"Arah": way, **counts[way], "Melintas": sum(counts[way].values()),
                         "Arus (kend/jam)": number(flow), "Arus setara (SMP/jam)": number(smp), "Derajat kejenuhan": number(dj, 2), "Status": status,
                         "_flow": flow, "_smp": smp, "_dj": dj})
        st.caption("Garis hitam pada meter adalah batas derajat kejenuhan 0,85.")

    busiest, worst = max(rows, key=lambda r: r["_flow"]), max(rows, key=lambda r: r["_dj"])
    kpi[0].metric("Kendaraan melintas", sum(r["Melintas"] for r in rows), border=True)
    kpi[1].metric("Arah teramai", busiest["Arah"].replace("Arah ", ""), border=True)
    kpi[2].metric("Derajat kejenuhan tertinggi", number(worst["_dj"], 2), border=True)
    kpi[3].metric("Arus setara tertinggi (SMP/jam)", number(max(r["_smp"] for r in rows)), border=True,
                  help="Pembilang derajat kejenuhan: arus kendaraan per jam setelah tiap class dikali bobotnya (EMP).")
    verdict = "kedua arah masih baik" if all(r["Status"] == "Masih baik" for r in rows) else f"{worst['Arah']} perlu penanganan"
    finding(headline, f"Dalam {number(seconds)} detik rekaman, {sum(r['Melintas'] for r in rows)} kendaraan melintas; {verdict} "
                      f"(derajat kejenuhan tertinggi {number(worst['_dj'], 2)}, batas 0,85).")

    report_table = pd.DataFrame(rows).drop(columns=["_flow", "_smp", "_dj"])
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
    slot.html(f'<img src="data:image/jpeg;base64,{data}" alt="Frame video contoh dengan bounding box, ID tracking, dan counting line" '
              f'style="width:100%;max-width:{small.shape[1]}px;border-radius:10px">')


def show_counts(counts):
    cols = st.container(key="dua_hitungan").columns(4)
    for col, name in zip(cols, main.CLASSES):
        col.metric(name, counts[name], border=True)
    cols[3].metric("Total terdeteksi", sum(counts.values()), border=True)


def coba():
    st.title("Coba")
    st.caption("Di halaman ini model bekerja langsung di server Streamlit, tanpa GPU. Foto: satu inference dengan E12. "
               "Video contoh: inference, tracking, dan line crossing tiap frame yang diambil.")
    headline = st.empty()       # kalimat temuan diisi setelah model selesai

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
        st.caption("640 lebih cepat. 1280 untuk kendaraan kecil, jauh, atau tertutup sebagian. Di uji kami: di CCTV, bus besar yang dekat "
                   "garis hilang di 1280 tetapi tidak di 640; di parkiran, dua mobil yang tertutup sebagian terlewat di 640. "
                   "Bawaan: foto parkir 1280, foto tol dan video 640.")

    with work:
        if source == "Foto contoh":
            image = cv2.imread(f"contoh/{SAMPLES[case]}.jpg")
            boxes = main.detect(get_model(), image, conf, imgsz)
            counts = main.count(boxes)
            show_counts(counts)
            with st.container(key="ubin_foto"):
                st.image(main.draw(image, boxes), channels="BGR", output_format="JPEG", width=320 if case == "Parkir" else "stretch",
                         alt=f"Foto contoh {case.lower()} dengan bounding box hasil model E12")
                st.caption(f"Foto contoh {case.lower()} · model E12 · image size {imgsz} · confidence threshold {number(conf, 2)}")
            detail = ", ".join(f"{n} {name}" for name, n in counts.items())
            finding(headline, f"Di foto contoh {case.lower()}, E12 menemukan {sum(counts.values())} kendaraan: {detail}.")

        else:
            key = SAMPLES[case]
            ways = main.SETTINGS[key]["ways"]
            st.caption(f"Video contoh 30 detik. Kendaraan dihitung saat titik {main.SETTINGS[key]['point']} bounding box-nya melintasi garis putih. "
                       "Model E12 menghitung car, van, dan bus; model kedua, YOLO26m pretrained COCO, menghitung non class (bounding box putih). "
                       f"Frame sampling 1 dari {main.SETTINGS[key]['stride']}."
                       + (" Di atas garis tipis (zona hitung) bounding box tidak digambar: di sana kendaraan terlalu kecil dan class-nya sering salah."
                          if main.SETTINGS[key]["zone"] else "")
                       + " Di Streamlit Cloud, video tol selesai dalam ±2-2,5 menit dan parkir ±1 menit (diukur dua kali, 25 dan 27 November); "
                         "jangan ubah pengaturan selama berjalan, karena video akan mulai dari awal.")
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
                rows = pd.DataFrame([{"Arah": way, **counts[way], "Total": sum(counts[way].values())} for way in ways])
                with st.container(key="ubin_hasil_video"):
                    st.markdown("**Hitungan 30 detik**")
                    table(rows)
                finding(headline, f"Dalam 30 detik video {case.lower()}, {sum(rows['Total'])} kendaraan melintasi counting line: "
                                  + "; ".join(f"{way} {total}" for way, total in zip(rows["Arah"], rows["Total"])) + ".")


# ====================================================================================================
# 5. HALAMAN KINERJA MODEL: model card E12 (format Model Cards, Mitchell dkk. 2019)
# ====================================================================================================

MODELS = {"E2": "E2_n_clean_default", "E7": "E7_n_masked_default", "E11": "E11_n_plus_default", "E12": "E12_n_plus_cimanggis"}


def story_data():
    """Empat model pada empat lapis uji: test set, field test (foto jalan), bus di CCTV Cawang, dan hitungan di CCTV Cimanggis.
    None = model itu tidak diuji di ukuran tersebut."""
    experiments = pd.read_csv("data/experiments.csv").set_index("name")
    field = pd.read_csv("data/uji_lapangan.csv").query("`Image size` == 1280")
    field = dict(zip(field["Model"].str.split().str[0], field["Ditemukan"].str.rstrip("%").str.replace(",", ".").astype(float)))
    return pd.DataFrame([{"Model": short, "mAP50 test set": experiments.loc[name, "mAP50"], "Field test": field[short],
                          "CCTV sore": tested("Hitungan sore", f"{short} + YOLO26m"), "Bus Cawang": tested("Bus Cawang", short)}
                         for short, name in MODELS.items()])


# Tiap lapis uji: judul panel (apa yang diukur · di mana), nilai sempurna (ujung sumbu), dan cara menulis angkanya
MEASURES = {
    "mAP50 test set": ("mAP50 · test set (220 image)", 1, lambda v: number(v, 3)),
    "Field test": ("Kendaraan ditemukan · field test (15 foto)", 100, lambda v: f"{number(v, 1)}%"),
    "Bus Cawang": ("Bus dikenali sebagai bus · CCTV Cawang", 2, lambda v: f"{v:.0f} dari 2"),
    "CCTV sore": ("Hitungan cocok manual · CCTV Cimanggis, 60 detik", 78, lambda v: f"{v:.0f} dari 78"),
}


def story_chart(data):
    """Versi (a): panel kecil berdampingan, satu grafik batang per ukuran. Batang E12 biru, model lain abu.
    Panjang batang dibandingkan dengan nilai sempurna, jadi semua panel memakai skala yang sama: 0 sampai sempurna.
    Versi (b), tabel rapor berwarna, ada di catatan/purwarupa/grafik_versi_b.py dengan nama fungsi yang sama."""
    with st.container(key="dua_cerita"):
        for col, (column, (title, perfect, write)) in zip(st.columns(len(MEASURES)), MEASURES.items()):
            panel = data[["Model", column]].assign(
                nilai=data[column].fillna(0) / perfect,
                tulisan=[write(v) if pd.notna(v) else "tidak diuji" for v in data[column]],
                warna=["E12" if m == "E12" else "lain" for m in data["Model"]])
            what, where = title.split(" · ")      # dua baris: apa yang diukur, lalu di mana
            base = alt.Chart(panel, title=alt.Title(what, subtitle=where, fontSize=13, fontWeight=500, subtitleFontSize=11, subtitleColor="#535E78", anchor="start")).encode(
                y=alt.Y("Model:N", sort=list(MODELS), title=None, axis=alt.Axis(labelFontSize=12, ticks=False, domain=False, labelOverlap=False)))
            bars = base.mark_bar(height=16, cornerRadiusEnd=3).encode(
                x=alt.X("nilai:Q", scale=alt.Scale(domain=[0, 1.8]), axis=None),
                color=alt.Color("warna:N", scale=alt.Scale(domain=["E12", "lain"], range=["#1557D6", "#B8C0D2"]), legend=None))
            words = base.mark_text(align="left", dx=5, fontSize=12, color="#101A33").encode(x="nilai:Q", text="tulisan:N")
            col.altair_chart((bars + words).properties(height=170).configure(background="#FFFFFF"), width="stretch",
                             alt=f"{title}: " + ", ".join(f"{m} {t}" for m, t in zip(panel["Model"], panel["tulisan"])))


LIMITS = """
1. **Truk dan motor bukan class E12.** Di video, truk dihitung sebagai non class oleh model kedua, yang kadang juga menyebut bus sebagai truk (di potongan sore: model 0 bus, E12 saja 1 per arah). Di foto, truk tidak dihitung atau terhitung car. Motor tidak dihitung.
2. **Bus yang terlihat dari belakang sering terlewat.** E11 menghitung 1 dari 3 bus di Cimanggis 22 November; perbaikan E12 belum terbukti, karena rekaman uji tidak memuat bus yang menjauh.
3. **Hitungan video baru dibandingkan dengan hitungan manual di dua potongan 60 detik, oleh satu penghitung:** temuan awal, bukan angka akurasi.
4. **Saat macet, hitungan tidak bisa dipercaya:** kendaraan yang berhenti tidak melintasi garis.
5. **Di foto jalan padat, model menemukan sekitar 4 dari 10 kendaraan** (field test, di luar domain).
6. **Van dan car masih tertukar.** Di Cimanggis 24 November, 2 dari 15 van terbaca car dan 4 kendaraan bukan van disebut van.
7. **Untuk bus, E12 hanya seri dengan E11** (1 dari 1 di Cimanggis; 2 dari 2 di Cawang, ditambah 1 truk boks terhitung bus), padahal aturan memilih yang ditetapkan sebelum uji meminta E12 lebih tepat untuk bus dan van. E12 tetap dipakai atas keputusan pemilik proyek.
8. **Label frame CCTV belum bersih.** Ada kendaraan dengan dua bounding box berbeda class, sisa label awal yang tidak terhapus (dua class E12: 5 kendaraan di set 75 frame dan 1 di Cimanggis; class E12 + truk: 45 dan 16). Bounding box truk dilewati add_frames di trainer.py, jadi pasangannya ikut masuk training; dampaknya ke E11 dan E12 belum diukur.
"""


def kinerja():
    data = story_data()
    e2, e12 = data.set_index("Model").loc["E2"], data.set_index("Model").loc["E12"]
    st.title("Kinerja model")
    st.caption("Model card E12, disusun mengikuti format Model Cards (Mitchell dkk., 2019): model, data, metric, hasil uji, kegunaan, dan batas.")
    finding(st, f"mAP50 E12 di test set {number((e2['mAP50 test set'] - e12['mAP50 test set']) * 100, 1)} poin di bawah E2, "
                f"tetapi di CCTV tol E12 lebih tepat: bus dikenali {e12['Bus Cawang']:.0f} lawan {e2['Bus Cawang']:.0f} dari 2 (CCTV Cawang), "
                f"dan hitungan cocok dengan manual {e12['CCTV sore']:.0f} lawan {e2['CCTV sore']:.0f} dari 78 kendaraan (CCTV Cimanggis).")

    experiments = pd.read_csv("data/experiments.csv")
    chosen = experiments[experiments["name"] == MODELS["E12"]].iloc[0]
    left, right = st.columns(2)
    with left, st.container(key="ubin_model"):
        st.markdown("**Model dan data**")
        facts({"Model": "E12 · YOLO26n (Ultralytics)", "Class": "car, van, bus",
               "Training": f"fine-tuning {chosen['epochs']} epoch, image size 640",
               "Data training": "dataset Purwadhika + 105 frame CCTV tol yang dilabeli sendiri",
               "Test set": "220 image dataset Purwadhika, sama untuk semua eksperimen",
               "Di video": "+ YOLO26m pretrained COCO, hanya class truck, dihitung sebagai non class",
               "Weights": "models/best.pt"})
    with right, st.container(key="dua_metrik"):
        rows = [st.columns(2), st.columns(2)]
        rows[0][0].metric("mAP50", number(chosen["mAP50"], 3), border=True, help="Rata-rata AP per class, bounding box dianggap benar bila IoU minimal 0,5.")
        rows[0][1].metric("mAP50-95", number(chosen["mAP50-95"], 3), border=True, help="Rata-rata mAP pada IoU 0,5 sampai 0,95: menilai juga ketepatan letak bounding box.")
        rows[1][0].metric("Precision", number(chosen["precision"], 3), border=True, help="Dari semua prediction, berapa bagian yang benar.")
        rows[1][1].metric("Recall", number(chosen["recall"], 3), border=True, help="Dari semua ground truth, berapa bagian yang ditemukan.")
        ap50 = {name: chosen[f"AP50_{name}"] for name in main.CLASSES}
        lowest = min(ap50, key=ap50.get)
        st.caption("Dihitung Ultralytics di test set. Precision dan recall: pada confidence yang memaksimalkan F1, rata-rata per class. "
                   f"Patokan dari Pak Herman: mAP50 minimal 0,85 dan AP50 tiap class minimal 0,80. E12: mAP50 {number(chosen['mAP50'], 3)}; "
                   f"AP50 terendah {number(ap50[lowest], 3)} ({lowest}); " + ", ".join(f"{n} {number(v, 3)}" for n, v in ap50.items()) + ".")

    with st.container(key="ubin_cerita"):
        st.markdown("**Kenapa E12: empat model di empat lapis uji**")
        story_chart(data)
        st.caption("E2: patokan tanpa data leakage. E7: kendaraan tanpa label di train set ditutup (masking). E11: ditambah 75 frame CCTV. "
                   "E12: ditambah 30 frame Cimanggis. Field test di image size 1280. "
                   "Hitungan di CCTV Cimanggis memakai model ini + YOLO26m untuk non class; E7 dan E11 tidak diuji di potongan itu. "
                   f"Di test set keempat model berselisih paling banyak {number((data['mAP50 test set'].max() - data['mAP50 test set'].min()) * 100, 1)} poin; "
                   "di CCTV, model yang ikut dilatih frame CCTV (E11, E12) lebih tepat, walau bus sungguhan di Cawang hanya 2.")

    with st.container(key="ubin_batas"):
        st.markdown("**Bisa dipakai untuk**")
        st.markdown("- Menghitung car, van, dan bus yang melintas counting line di CCTV tol dengan sudut pandang seperti kamera latih "
                    "(Cimanggis, Cawang, Cikupa), saat lalu lintas lancar. Hasilnya perkiraan untuk laporan arus.\n"
                    "- Memperkirakan kendaraan masuk dan keluar gerbang parkir (belum dibandingkan dengan hitungan manual).\n"
                    "- Tidak untuk keputusan yang menuntut angka pasti, misalnya penagihan per kendaraan.")
        st.markdown("**Batas**")
        st.markdown(LIMITS)

    with st.container(key="ubin_lapis"):
        st.markdown("**Empat lapis uji**")
        layers, manual = st.columns([3, 2])
        with layers:
            table(pd.DataFrame([
                {"Lapis": "1. Test set", "Data": "220 image dataset Purwadhika", "E12": f"mAP50 {number(e12['mAP50 test set'], 3)}",
                 "Pembanding": f"E2 {number(e2['mAP50 test set'], 3)}"},
                {"Lapis": "2. Field test", "Data": "15 foto jalan, 171 kendaraan ditandai tangan", "E12": f"{number(e12['Field test'], 1)}% ditemukan",
                 "Pembanding": f"E2 {number(e2['Field test'], 1)}%, E7 {number(data.set_index('Model').loc['E7', 'Field test'], 1)}%"},
                {"Lapis": "3. Uji CCTV", "Data": "kamera latih, rekaman hari lain", "E12": f"van benar 13 dari 15; bus Cawang {e12['Bus Cawang']:.0f} dari 2",
                 "Pembanding": f"E11 van 10 dari 15; E2 bus {e2['Bus Cawang']:.0f} dari 2"},
                {"Lapis": "4. Hitungan manual", "Data": "potongan sore 60 detik, tanpa motor", "E12": f"{e12['CCTV sore']:.0f} dari 78 (+ YOLO26m)",
                 "Pembanding": f"E2 + YOLO26m {e2['CCTV sore']:.0f}"},
            ]), wide=True)
        with manual:
            counted = TESTS[TESTS["uji"].str.startswith("Hitungan")]
            cell = lambda r: f"{r['arah_cimanggis']:.0f} + {r['arah_cibitung']:.0f} = <b>{r['total']}</b>"
            grid = pd.DataFrame({"Penghitung": counted["model"].unique()})
            grid["Pagi (memilih)"] = [cell(counted[counted["uji"].str.startswith("Hitungan pagi") & (counted["model"] == m)].iloc[0]) for m in grid["Penghitung"]]
            grid["Sore (uji)"] = [cell(counted[counted["uji"].str.startswith("Hitungan sore") & (counted["model"] == m)].iloc[0]) for m in grid["Penghitung"]]
            table(grid)
        trucks = pd.read_csv("data/hitungan_manual.csv").groupby("potongan", sort=False)["manual_non_class"].sum()
        st.caption("Hitungan manual: Arah Cimanggis + Arah Cibitung, 60 detik CCTV Cimanggis-Cibitung, tanpa motor; truk dan pikap "
                   f"(non class) di antaranya: pagi {trucks.iloc[0]}, sore {trucks.iloc[1]}. Potongan pagi dipakai memilih model kedua dan aturannya; "
                   "potongan sore (diundi) adalah uji. E12 dijalankan ulang bersama E2 sebagai kontrol, dan angkanya sama dengan angka lama. "
                   "Selisih per arah di potongan sore: E12 + YOLO26m 4, E2 + YOLO26m 9. Sumber: data/uji_e2.csv.")

    with st.expander(f"Riwayat {len(experiments)} eksperimen: tiap eksperimen menjawab satu pertanyaan"):
        table(pd.read_csv("data/perjalanan_eksperimen.csv"), wide=True)
        st.caption("Harga yang dibayar E11 dan E12: di field test (foto jalan dari dekat, bukan CCTV) keduanya lebih rendah dari E7, 40,9% lawan 46,8%.")

    with st.expander("Domain adaptation dan human-in-the-loop"):
        st.markdown(
            "- **Domain shift.** Dataset Purwadhika kebanyakan berisi satu kendaraan dari dekat (rata-rata 2 bounding box per image). "
            "CCTV tol melihat dari atas, padat, dan berisi kendaraan khas Indonesia. Model yang bagus di test set bisa melemah di CCTV.\n"
            "- **Domain adaptation.** Frame dari kamera tujuan dilabeli lalu ikut dilatih. E11: 75 frame (45 Cawang, 30 Cikupa, 22 November). "
            "E12: ditambah 30 frame Cimanggis (22 November), karena di kamera itu bus yang terlihat dari belakang terlewat.\n"
            "- **Temporal hold-out.** Model diuji di rekaman kamera yang sama pada hari lain: Cawang 23 November dan Cimanggis 24 November. "
            "Kamera sama, waktu berbeda, jadi data baru.\n"
            "- **Human-in-the-loop.** Model memberi label awal (YOLO26m pretrained COCO untuk car dan bus; van dari E7, karena COCO tidak punya "
            "class van), lalu tiap frame diperiksa dan dibetulkan manusia di alat label buatan sendiri. Untuk 75 frame E11, label awal diubah "
            "di 65 frame (203 perubahan bounding box): van hanya 2 bounding box, menjadi 88, dan label awal menyebut 10 truk sebagai bus. "
            "Untuk 30 frame Cimanggis E12: 16 frame diubah (31 perubahan); van 0 menjadi 6.")
        before, after = st.columns(2)
        before.image("data/label_awal_cawang.jpg", caption="Label awal dari model: car 30, van 0, bus 1", alt="Frame CCTV Cawang dengan label awal dari model")
        after.image("data/label_reiner_cawang.jpg", alt="Frame CCTV Cawang setelah label diperiksa manusia",
                    caption="Setelah diperiksa manusia: car 28, van 2, bus 3. Kendaraan oranye di kiri masih berlabel bus, sisa label awal yang "
                            "terlewat (di 37 dari 45 frame Cawang kendaraan ini dilabeli van).")

    with st.expander("Aturan class: majority vote dicoba, tidak dipakai"):
        st.markdown("Satu kendaraan muncul di puluhan frame, dan class-nya bisa berganti. Yang dipakai: class pada frame saat kendaraan "
                    "melintasi garis. Pembanding: class yang paling sering muncul selama dilacak (majority vote).")
        table(pd.DataFrame([
            {"Aturan class": "Saat melintasi garis (dipakai)", "E11: van benar / salah sebut": "10 / 10", "E12: van benar / salah sebut": "13 / 4"},
            {"Aturan class": "Majority vote", "E11: van benar / salah sebut": "3 / 3", "E12: van benar / salah sebut": "4 / 0"},
        ]))
        st.caption("Van yang jauh lebih sering terbaca car dan baru terbaca van saat dekat, jadi majority vote mengubah kebanyakan van menjadi car. "
                   "Rekaman Cimanggis 24 November, 15 van di lembar periksa.")

    with st.expander("Kurva training E12"):
        curve = pd.read_csv("data/results_E12.csv").rename(columns=str.strip)
        curve = curve.rename(columns={"metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50-95", "train/box_loss": "train", "val/box_loss": "validation"})
        best = curve.loc[curve["mAP50-95"].idxmax()]
        loss, score = st.columns(2)
        loss.line_chart(curve, x="epoch", y=["train", "validation"], y_label="box loss", height=240)
        score.line_chart(curve, x="epoch", y=["mAP50", "mAP50-95"], y_label="validation", height=240)
        st.caption(f"Loss train turun terus; loss validation mendatar sejak sekitar epoch 23. Ultralytics 8.4.216 memilih best.pt dengan fitness = "
                   f"mAP50-95 saja: di E12 epoch {best['epoch']:.0f} (mAP50-95 validation {number(best['mAP50-95'], 3)}; "
                   f"mAP50 di epoch itu {number(best['mAP50'], 3)}, juga yang tertinggi).")

    with st.expander("Confusion matrix E12 di test set"):
        full = json.load(open("data/confusion_conf025.json"))[MODELS["E12"]]
        names = ["bus", "car", "van"]
        matrix = [row[:3] for row in full[:3]]      # hanya tiga class; baris dan kolom background tidak ditampilkan
        missed, extra = int(sum(full[3][:3])), int(sum(row[3] for row in full[:3]))
        top = max(max(row) for row in matrix)
        cells = ""
        for i, row in enumerate(matrix):
            cells += f"<tr><th>prediction {names[i]}</th>"
            for j, value in enumerate(row):
                alpha = max(value / top, 0.05)  # makin banyak, makin biru
                color = "#FFFFFF" if alpha > 0.5 else "#101A33"
                cells += f'<td style="background:rgba(21,87,214,{alpha:.2f});color:{color};text-align:center">{int(value)}</td>'
            cells += "</tr>"
        header = "".join(f"<th>ground truth {n}</th>" for n in names)
        st.html(f'<div class="ll-scroll"><table class="ll-table"><tr><th></th>{header}</tr>{cells}</table></div>')
        st.caption(f"Diagonal = benar (98 bus, 210 car, 53 van; E11: 93, 209, 55). Di luar diagonal = class tertukar. Tidak ditampilkan: {missed} ground truth "
                   f"yang terlewat, dan {extra} prediction di tempat tanpa label (sebagian adalah kendaraan sungguhan yang tidak diberi label di test set). "
                   "Dihitung pada confidence threshold 0,25.")

    with st.expander("Field test: uji di luar domain (15 foto jalan, bukan CCTV; 171 kendaraan ditandai tangan)"):
        table(pd.read_csv("data/uji_lapangan.csv"))
        st.caption("Foto diambil dari Wikimedia Commons dan Pexels. Ditemukan = benar + salah class. E12 di image size 1280: 63 benar + 7 salah class "
                   "dari 171 = 40,9%; yang class-nya benar 36,8%. Rata-rata 11,4 kendaraan per foto, berdempetan: jauh lebih padat dari dataset "
                   "Purwadhika, jadi lebih dari separuh kendaraan terlewat. Di uji ini E7 lebih baik dari E11 dan E12. Baris E11 dan E12 diukur ulang "
                   "di PC 24 November dalam satu run; pengukuran E11 sebelumnya di 640 memberi 39,8% (selisih 1 kendaraan).")

    with st.expander("Uji CCTV: video yang tidak berlabel, diperiksa per kendaraan"):
        table(pd.DataFrame([
            {"Uji": "Cawang 23 November: bus terhitung sebagai bus", "E2": "0 dari 2", "E7": "0 dari 2", "E11": "2 dari 2", "E12": "2 dari 2, ditambah 1 truk boks"},
            {"Uji": "Cimanggis 24 November: van benar, dari 15 van", "E2": "–", "E7": "–", "E11": "10, dengan 10 salah sebut van", "E12": "13, dengan 4 salah sebut van"},
            {"Uji": "Cimanggis 24 November: bus terhitung sebagai bus", "E2": "–", "E7": "–", "E11": "1 dari 1", "E12": "1 dari 1"},
        ]), wide=True)
        st.caption("Van dinilai buta: lembar kendaraan diberi nomor tanpa nama model, lalu ditandai manusia. Lembar hanya memuat kendaraan yang "
                   "pernah disebut van oleh salah satu model, jadi 15 bukan jumlah semua van di video. Jumlah bus sangat sedikit (1-2 per rekaman): "
                   "temuan awal, bukan bukti kuat. Bus yang menjauh, kelemahan yang dituju E12, tidak muncul di rekaman uji 24 November. "
                   "E2 di Cawang: kedua bus terhitung car.")
        st.markdown("**Rincian per rekaman**")
        table(pd.read_csv("data/uji_cctv.csv").drop(columns="Uji"), wide=True)


# ====================================================================================================
# 6. NAVIGASI
# ====================================================================================================

page = st.navigation([
    st.Page(pantau, title="Pantau", icon=":material/videocam:", default=True),
    st.Page(coba, title="Coba", icon=":material/play_circle:", url_path="coba"),
    st.Page(kinerja, title="Kinerja model", icon=":material/monitoring:", url_path="kinerja"),
])
st.sidebar.caption("Model E12 (YOLO26n) untuk car, van, dan bus. Di video ditambah model kedua, YOLO26m pretrained COCO, untuk non class.\n\n"
                   "**Non class**: kendaraan yang bukan class E12, yaitu truk, pikap, dan truk boks. Hanya dihitung di video; foto memakai E12 saja. "
                   "Motor tidak dihitung.")
page.run()
