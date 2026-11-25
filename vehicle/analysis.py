"""Analisis di atas hitungan kendaraan: arus dan status ruas (mode Ruas jalan), estimasi pendapatan (mode GPO).

Sumber angka ruas jalan: Pedoman Kapasitas Jalan Indonesia (PKJI) 2023.
"""

# Ekuivalensi mobil penumpang. PKJI 2023 Tabel 4-11: kendaraan sedang (bus besar, truk besar) 1,3.
# Non class memakai 1,3; catatan: PKJI menggolongkan pikap dan truk kecil sebagai mobil penumpang (1,0).
EMP = {"car": 1.0, "van": 1.0, "bus": 1.3, "non class": 1.3}
DJ_LIMIT = 0.85                                 # batas derajat kejenuhan
TARIF_DEFAULT = {"car": 35000, "van": 35000, "bus": 45000, "non class": 45000}   # contoh tarif flat masuk kawasan (Ancol); non class = bus (asumsi)


def flow_per_hour(total, seconds):
    """Arus: jumlah kendaraan yang melintas, diubah ke kendaraan per jam."""
    return total / seconds * 3600


def equivalent_flow(counts, seconds):
    """Arus setara (SMP/jam): tiap class dikali EMP-nya."""
    return sum(counts[name] * EMP[name] for name in counts) / seconds * 3600


def saturation(smp_per_hour, lanes, capacity_per_lane):
    """Derajat kejenuhan = arus setara ÷ kapasitas ruas."""
    return smp_per_hour / (lanes * capacity_per_lane)


def status(dj):
    return "Masih baik" if dj <= DJ_LIMIT else "Perlu penanganan"


def revenue(counts, tarif):
    """Estimasi pendapatan GPO = jumlah masuk tiap class × tarifnya."""
    return sum(counts[name] * tarif[name] for name in counts)
