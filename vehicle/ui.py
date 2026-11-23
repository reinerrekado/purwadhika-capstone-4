"""Potongan tampilan yang dipakai lebih dari satu halaman."""
import streamlit as st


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
