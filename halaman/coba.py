"""Halaman Coba: model bekerja langsung di server, pada foto contoh dan video contoh 30 detik."""
import base64
import time

import cv2
import pandas as pd
import streamlit as st

from vehicle import detect, video
from vehicle.ui import number, table

SAMPLES = {"Tol": "ruas", "Parkir": "gpo"}


@st.cache_resource
def get_model():
    """Model dimuat sekali dan dipakai ulang untuk semua foto."""
    return detect.load_model()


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
    for col, name in zip(cols, detect.CLASSES):
        col.metric(name.capitalize(), counts[name], border=True)
    cols[3].metric("Terlihat", sum(counts.values()), border=True)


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
        boxes = detect.detect(get_model(), image, conf, imgsz)
        show_counts(detect.count(boxes))
        with st.container(key="ubin_foto"):
            st.image(detect.draw(image, boxes), channels="BGR", output_format="JPEG")
            st.caption(f"Foto contoh {case.lower()} · model E12 · image size {imgsz} · confidence threshold {number(conf, 2)}")

    else:
        key = SAMPLES[case]
        ways = video.SETTINGS[key]["ways"]
        st.caption(f"Video contoh 30 detik. Kendaraan dihitung saat titik {video.SETTINGS[key]['point']} bounding box-nya melintasi garis putih. "
                   "Car, van, bus dari model E12; non class (truk, pikap, truk boks; kotak putih) dari model YOLO26m pretrained COCO. "
                   f"Frame sampling 1 dari {video.SETTINGS[key]['stride']}."
                   + (" Di atas garis tipis (zona hitung) kotak tidak digambar: di sana kendaraan terlalu kecil dan class-nya sering salah." if video.SETTINGS[key]["zone"] else ""))
        if st.button(f"Jalankan video contoh {case.lower()}", type="primary"):
            progress = st.progress(0.0, text="Memulai")
            top = st.columns(2)
            metric_slots = [top[0].empty(), top[1].empty()]
            frame_slot = st.empty()
            start = shown = time.time()
            for frame, counts, second in video.run(f"contoh/{key}_30s.mp4", key, conf, imgsz, panel=False):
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
