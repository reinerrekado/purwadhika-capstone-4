"""Halaman Coba berkas sendiri: model bekerja langsung di server, pada foto contoh, video contoh 30 detik, atau foto unggahan."""
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from vehicle import detect, video
from vehicle.ui import number, table

SAMPLES = {"Tol": "ruas", "Parkir": "gpo"}


@st.cache_resource
def get_model():
    """Model dimuat sekali dan dipakai ulang untuk semua foto."""
    return detect.load_model()


def show_counts(counts):
    cols = st.columns(4)
    for col, name in zip(cols, detect.CLASSES):
        col.metric(name.capitalize(), counts[name], border=True)
    cols[3].metric("Terlihat", sum(counts.values()), border=True)


st.title("Coba berkas sendiri")
st.caption("Di halaman ini model bekerja langsung di server Streamlit, tanpa GPU. Foto: satu inference. Video contoh: inference dan tracking tiap frame yang diambil.")

settings, work = st.columns([1, 3])
with settings, st.container(key="ubin_pengaturan"):
    st.markdown("**Pengaturan**")
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05, help="Bounding box dengan confidence di bawah angka ini dibuang.")
    imgsz = st.pills("Image size", [640, 1280], default=640) or 640
    st.caption("640: lebih cepat, lebih baik untuk kendaraan besar. 1280: untuk kendaraan kecil atau jauh.")

with work:
    source = st.pills("Sumber", ["Foto contoh", "Video contoh", "Foto sendiri"], default="Foto contoh", label_visibility="collapsed") or "Foto contoh"

    if source == "Foto contoh":
        case = st.pills("Kasus", list(SAMPLES), default="Tol", key="foto_kasus") or "Tol"
        image = cv2.imread(f"contoh/{SAMPLES[case]}.jpg")
        boxes = detect.detect(get_model(), image, conf, imgsz)
        show_counts(detect.count(boxes))
        with st.container(key="ubin_foto"):
            st.image(detect.draw(image, boxes), channels="BGR", output_format="JPEG")
            st.caption(f"Foto contoh {case.lower()} · model E11 · image size {imgsz} · confidence threshold {number(conf, 2)}")

    elif source == "Video contoh":
        case = st.pills("Kasus", list(SAMPLES), default="Tol", key="video_kasus") or "Tol"
        key = SAMPLES[case]
        ways = video.SETTINGS[key]["ways"]
        st.caption(f"Video contoh 30 detik. Kendaraan dihitung saat titik {video.SETTINGS[key]['point']} bounding box-nya melintasi garis putih. "
                   f"Frame sampling 1 dari {video.SETTINGS[key]['stride']}.")
        if st.button(f"Jalankan video contoh {case.lower()}", type="primary"):
            progress = st.progress(0.0, text="Memulai")
            top = st.columns(2)
            metric_slots = [top[0].empty(), top[1].empty()]
            frame_slot = st.empty()
            start = time.time()
            for frame, counts, second in video.run(f"contoh/{key}_30s.mp4", key, conf, imgsz):
                for slot, way in zip(metric_slots, ways):
                    slot.metric(way, sum(counts[way].values()), border=True)
                scale = 960 / max(frame.shape[:2])          # sisi terpanjang 960 px, juga untuk video potret
                small = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
                frame_slot.image(small, channels="BGR", output_format="JPEG")
                progress.progress(min(second / 30, 1.0), text=f"Detik video {second:.0f} dari 30")
            progress.progress(1.0, text=f"Selesai dalam {time.time() - start:.0f} detik")
            rows = pd.DataFrame([{"Arah": way, **{k.capitalize(): v for k, v in counts[way].items()}, "Total": sum(counts[way].values())} for way in ways])
            with st.container(key="ubin_hasil_video"):
                st.markdown("**Hitungan 30 detik**")
                table(rows)

    else:
        files = st.file_uploader("Foto (JPG atau PNG), boleh lebih dari satu", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if files:
            rows, images = [], []
            for file in files:
                image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                boxes = detect.detect(get_model(), image, conf, imgsz)
                rows.append({"Foto": file.name, **detect.count(boxes), "Total": len(boxes)})
                images.append((file.name, detect.draw(image, boxes)))
            recap = pd.DataFrame(rows)
            show_counts({name: int(recap[name].sum()) for name in detect.CLASSES})
            with st.container(key="ubin_rekap"):
                a, b = st.columns([3, 1], vertical_alignment="center")
                a.markdown(f"**Rekap {len(files)} foto**")
                b.download_button("Unduh CSV", recap.to_csv(index=False), "lalins_foto.csv", type="primary", width="stretch")
                table(recap)
            for name, drawn in images:
                st.image(drawn, channels="BGR", output_format="JPEG", caption=name)
