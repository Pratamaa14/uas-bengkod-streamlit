import numpy as np

def bersihkan(data):
    x = data.copy()
    for kolom in x.select_dtypes(exclude="number"):
        teks = x[kolom].str.strip().str.lower()
        x[kolom] = teks.replace(["?", "-", "tidak diisi", ""], np.nan)

    x["lama_pengalaman_thn"] = x["lama_pengalaman_thn"].str.replace(" tahun", "", regex=False)
    x["ukuran_perusahaan"] = x["ukuran_perusahaan"].replace("oct-49", "10-49")

    # Perbaiki salah skala indeks kota (mis. 9.2 -> 0.92), sisanya di luar 0-1 -> NaN
    indeks = x["indeks_pembangunan_kota"]
    x["indeks_pembangunan_kota"] = np.where((indeks > 1) & (indeks <= 10), indeks / 10, indeks)
    x["indeks_pembangunan_kota"] = x["indeks_pembangunan_kota"].where(
        x["indeks_pembangunan_kota"].between(0, 1)
    )

    for kolom, batas in [("skor_tes_awal", 100), ("skor_kepuasan_kerja", 100)]:
        x[kolom] = x[kolom].where(x[kolom].between(0, batas))

    # Gaji <= 0 tidak wajar -> NaN
    x["estimasi_gaji_bulanan_juta"] = x["estimasi_gaji_bulanan_juta"].where(
        x["estimasi_gaji_bulanan_juta"] > 0
    )

    jam = x["jam_pelatihan"]
    x["jam_pelatihan"] = np.log1p(jam.where(jam >= 0))
    return x
