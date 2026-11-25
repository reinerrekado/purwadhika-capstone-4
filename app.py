"""Lalins: aplikasi Streamlit untuk menghitung kendaraan (car, van, bus) dari rekaman kamera.

Jalankan:  streamlit run app.py
Berkas ini hanya mengatur tampilan umum dan navigasi; isi tiap halaman ada di folder halaman/.
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Lalins", page_icon="aset/lalins-mark.svg", layout="wide")
st.logo("aset/lalins-lockup.svg", size="large", icon_image="aset/lalins-mark.svg")
st.html(f"<style>{Path('aset/gaya.css').read_text()}</style>")      # bentuk elemen dari design system Lalins

page = st.navigation([
    st.Page("halaman/pantau.py", title="Pantau", icon=":material/videocam:", default=True),
    st.Page("halaman/coba.py", title="Coba", icon=":material/play_circle:", url_path="coba"),
    st.Page("halaman/kinerja.py", title="Kinerja model", icon=":material/monitoring:", url_path="kinerja"),
])
st.sidebar.caption("Model E12 · YOLO26n, ditambah YOLO26m COCO untuk non class\n\nVideo: car, van, dan bus dari E12; truk, pikap, dan truk boks dihitung sebagai non class. Foto: E12 saja.")
page.run()
