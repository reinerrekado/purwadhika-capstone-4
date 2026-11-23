"""Halaman Kinerja model: kenapa E11 dipilih, dengan angka dari training, test set, field test, dan uji CCTV."""
import json

import pandas as pd
import streamlit as st

from vehicle.ui import table

st.title("Kinerja model")
st.caption("Model terpilih: E11 (YOLO26n, dataset Vehicle ditambah 75 frame CCTV yang dilabeli sendiri). Test set: 220 image yang sama untuk semua eksperimen.")

experiments = pd.read_csv("training/experiments.csv")
e11 = experiments[experiments["name"] == "E11_n_plus_default"].iloc[0]
k = st.columns(4)
k[0].metric("mAP50 di test set", f"{e11['mAP50']:.3f}".replace(".", ","), border=True)
k[1].metric("mAP50-95", f"{e11['mAP50-95']:.3f}".replace(".", ","), border=True)
k[2].metric("Field test", "40,9%", help="Kendaraan ditemukan dari 171 yang ditandai tangan di 15 foto jalan, image size 1280.", border=True)
k[3].metric("Eksperimen", len(experiments), border=True)

with st.container(key="ubin_perjalanan"):
    st.markdown("**Sebelas eksperimen, tiap eksperimen menjawab satu pertanyaan**")
    table(pd.read_csv("data/perjalanan_eksperimen.csv"))
    st.caption("Harga yang dibayar E11: di field test (foto jalan dari dekat, bukan CCTV) ia lebih rendah dari E7, 40,9% lawan 46,8%.")

left, right = st.columns(2)
with left, st.container(key="ubin_kurva"):
    st.markdown("**Kurva training E11**")
    curve = pd.read_csv("data/results_E11.csv").rename(columns=str.strip)
    loss = curve[["epoch", "train/box_loss", "val/box_loss"]].rename(columns={"train/box_loss": "train", "val/box_loss": "validation"})
    st.line_chart(loss, x="epoch", y=["train", "validation"], y_label="box loss", height=240)
    st.line_chart(curve.rename(columns={"metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50-95"}), x="epoch", y=["mAP50", "mAP50-95"],
                  y_label="validation", height=240)
    st.caption("Loss train turun terus; loss validation mendatar sejak sekitar epoch 21. Yang dipakai best.pt dari epoch 28 (mAP50 validation 0,865).")

with right, st.container(key="ubin_confusion"):
    st.markdown("**Confusion matrix E11 di test set**")
    matrix = json.load(open("data/confusion_conf025.json"))["E11_n_plus_default"]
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
    st.caption("Diagonal = benar (93 bus, 209 car, 55 van). Baris background = terlewat. Kolom background = deteksi di tempat tanpa label; "
               "sebagian adalah kendaraan sungguhan yang tidak diberi label di test set. Dihitung pada confidence threshold 0,25.")

with st.container(key="ubin_lapangan"):
    st.markdown("**Field test: 15 foto jalan, 171 kendaraan ditandai tangan**")
    table(pd.read_csv("data/uji_lapangan.csv"))

with st.container(key="ubin_cctv"):
    st.markdown("**Uji CCTV: video yang tidak berlabel, diperiksa per kendaraan**")
    table(pd.read_csv("data/uji_cctv.csv"))

with st.container(key="ubin_batas"):
    st.markdown("**Batas model**")
    st.markdown("""
1. **Truk dan motor tidak dihitung.** Keduanya bukan class di dataset.
2. **Bus yang terlihat dari belakang sering terlewat.** Di video Cimanggis, 1 dari 3 bus terhitung sebagai bus.
3. **Hitungan video belum dibandingkan dengan hitungan manual.** Laporan arus adalah estimasi.
4. **Saat macet, hitungan tidak bisa dipercaya.** Kendaraan yang berhenti tidak melintasi garis.
5. **Di foto jalan padat, model menemukan kurang dari separuh kendaraan** (field test 40,9%).
""")
