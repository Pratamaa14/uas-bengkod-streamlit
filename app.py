from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(page_title="Prediksi pindah kerja", page_icon="📊", layout="wide")
st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.caption("Simulasi akhir pelatihan · Masukkan data profil peserta tanpa nama atau ID.")

@st.cache_resource
def muat_paket():
    return joblib.load(Path(__file__).with_name("model.joblib"))

paket = muat_paket()
model = paket["model"]
st.info(f"Model aktif: **{paket['nama']} (Hasil Hyperparameter Tuning)**")

def pilih(label, opsi):
    return st.selectbox(label, opsi + ["Tidak diketahui"])

data = {}
with st.form("peserta"):
    st.subheader("Profil dan pelatihan")
    kiri, kanan = st.columns(2)
    with kiri:
        data["indeks_pembangunan_kota"] = st.number_input(
            "Indeks pembangunan kota (0–1)", 0.0, 1.0, 0.920, 0.001, format="%.3f")
        data["jam_pelatihan"] = st.number_input("Jam pelatihan", min_value=0, value=60)
        data["skor_tes_awal"] = st.number_input("Skor tes awal", 0.0, 100.0, 70.0)
        data["jumlah_modul_selesai"] = st.number_input("Modul selesai", min_value=0, value=8)
    with kanan:
        data["pendidikan"] = pilih("Pendidikan", ["S1", "S2", "S3", "SMA", "SD"])
        data["jurusan"] = pilih("Jurusan", [
            "STEM", "Humaniora", "Seni", "Bisnis", "Tanpa jurusan", "Lainnya"])
        data["status_kuliah"] = pilih("Status kuliah", [
            "Tidak kuliah", "Kuliah paruh waktu", "Kuliah penuh waktu"])
        data["pengalaman_relevan"] = pilih("Pengalaman relevan", ["Ada", "Tidak ada"])

    st.subheader("Pengalaman dan pekerjaan")
    kiri, kanan = st.columns(2)
    with kiri:
        data["skor_kepuasan_kerja"] = st.number_input("Skor kepuasan kerja", 0.0, 100.0, 85.0)
        data["persentase_kenaikan_gaji"] = st.number_input("Kenaikan gaji (%)", 0.0, value=15.0)
        data["jarak_rumah_ke_kantor_km"] = st.number_input("Jarak ke kantor (km)", 0.0, value=10.0)
        data["estimasi_gaji_bulanan_juta"] = st.number_input("Gaji bulanan (juta Rp)", 0.0, value=20.0)
    with kanan:
        tahun = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
        data["lama_pengalaman_thn"] = st.selectbox(
            "Pengalaman (tahun)", tahun + ["Tidak diketahui"], index=10)
        data["jeda_pindah_kerja_thn"] = pilih("Jeda pindah kerja (tahun)", [
            "1", "2", "3", "4", ">4", "Belum pernah"])
        data["ukuran_perusahaan"] = pilih("Jumlah karyawan", [
            "100-500", "<10", "10-49", "50-99", "500-999", "1000-4999", "5000-9999", "10000+"])
        data["tipe_perusahaan"] = pilih("Tipe perusahaan", [
            "Swasta (PT)", "Startup tahap awal", "Startup berpendanaan", "Sektor publik", "LSM", "Lainnya"])
    tombol = st.form_submit_button("Prediksi", type="primary")

if tombol:
    baris = pd.DataFrame([data])[model.feature_names_in_]
    kelas = int(model.predict(baris)[0])
    skor = model.predict_proba(baris)[0, 1]
    label = "Ingin pindah kerja" if kelas == 1 else "Tidak ingin pindah kerja"
    st.subheader("Hasil prediksi")
    st.metric("Kelas prediksi", f"{kelas} · {label}")
    st.progress(float(skor), text=f"Skor model untuk kelas 1 sebesar {skor:.1%}")
    st.caption("Skor model belum dikalibrasi. Gunakan untuk simulasi analisis, bukan keputusan rekrutmen.")

st.divider()
st.subheader("Analisis dan Evaluasi Model")
kol1, kol2 = st.columns(2)
with kol1:
    st.markdown("**8 Fitur Paling Berpengaruh (Permutation Importance)**")
    grafik = paket["penting"].head(8).set_index("Fitur")["Penurunan F1"]
    st.bar_chart(grafik)
with kol2:
    st.markdown("**Perbandingan Performa 9 Model**")
    st.dataframe(paket["tabel"], hide_index=True)

with st.expander("Penjelasan fitur yang digunakan"):
    st.markdown("""
    - **Profil & Pelatihan:** Indeks pembangunan kota (skala 0–1), jenjang pendidikan, jurusan, status kuliah, pengalaman relevan, jam pelatihan, skor tes awal, dan jumlah modul selesai.
    - **Pengalaman & Pekerjaan:** Total lama pengalaman kerja, jeda pindah kerja sebelumnya, jumlah karyawan, tipe perusahaan saat ini, skor kepuasan kerja, persentase kenaikan gaji, jarak rumah ke kantor, dan estimasi gaji bulanan.
    - **Fitur yang dikeluarkan:** `sudah_ajukan_resign` dan `akses_lamaran_linkedin` dibuang karena berisiko menimbulkan *data leakage* (informasi baru muncul setelah niat pindah terbentuk), serta kolom ID dan fitur bervariasi tinggi/kurang relevan lainnya.
    """)
