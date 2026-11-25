"""Halaman Pantau: laporan dari rekaman yang sudah diproses di PC (vehicle/video.py).

Hitungan kendaraan dibaca dari contoh/<kasus>.json; halaman ini hanya menghitung rumusnya.
"""
import json

import pandas as pd
import streamlit as st

from vehicle import analysis
from vehicle.ui import direction_card, number, rupiah, table

SOURCES = {
    "Ruas jalan": {"case": "ruas", "caption": "CCTV Cimanggis-Cibitung KM 54 · rekaman 24 November 2026, 10.17 WIB"},
    "GPO": {"case": "gpo", "caption": "Gerbang parkir ruko · rekaman HP 22 November 2026, 11.12 WIB"},
}

left, right = st.columns([3, 2], vertical_alignment="bottom")
left.title("Pantau")
with right:
    mode = st.pills("Mode", list(SOURCES), default="Ruas jalan", label_visibility="collapsed") or "Ruas jalan"

source = SOURCES[mode]
report = json.load(open(f"contoh/{source['case']}.json"))
seconds, counts = report["seconds"], report["counts"]
st.caption(f"{source['caption']} · {number(seconds)} detik · **rekaman, bukan siaran langsung**")
settings = (f"Diproses di PC dengan vehicle/video.py: model {report['model']} · image size {report['imgsz']} · confidence threshold "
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
            cols = st.columns(len(analysis.TARIF_DEFAULT))
            tarif = {name: cols[n].number_input(name.capitalize(), value=value, step=5000, min_value=0)
                     for n, (name, value) in enumerate(analysis.TARIF_DEFAULT.items())}
            st.caption("Estimasi pendapatan = jumlah masuk tiap class × tarifnya. Tarif bawaan: contoh tiket masuk kawasan; non class disamakan dengan bus (asumsi).")
        k1.metric("Kendaraan masuk", sum(entered.values()), border=True)
        k2.metric("Kendaraan keluar", sum(counts["Keluar"].values()), border=True)
        k3.metric("Estimasi pendapatan", rupiah(analysis.revenue(entered, tarif)), border=True)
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
    st.stop()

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
        flow = analysis.flow_per_hour(sum(counts[way].values()), seconds)
        smp = analysis.equivalent_flow(counts[way], seconds)
        dj = analysis.saturation(smp, lanes[way], capacity)
        status = analysis.status(dj)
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
