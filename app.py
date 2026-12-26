import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import datetime

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. KONFIGURASI APLIKASI
# =========================================================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "random_forest_tuning_streamlit.joblib"


# =========================================================
# 3. FUNGSI IKON ICONIFY
# =========================================================

def iconify(icon_name, color="#6366F1", size=24):
    return f"""
        <img
            src="https://api.iconify.design/{icon_name}.svg?color={color}"
            width="{size}"
            height="{size}"
            style="vertical-align: middle;"
        />
    """


# =========================================================
# 4. MEMUAT MODEL
# =========================================================

@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact


try:
    artifact = load_model()

    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    target_mapping = artifact["target_mapping"]

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# =========================================================
# 4. MEMUAT MODEL
# =========================================================

@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact


try:
    artifact = load_model()

    model = artifact["model"]

    feature_columns = artifact["feature_columns"]
    target_mapping = artifact["target_mapping"]

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# =========================================================
# 5. SIDEBAR DAN NAVIGASI
# =========================================================

with st.sidebar:
    st.title("JobShift Predictor")
    st.caption("Employee Turnover Prediction")

    st.divider()

    st.markdown("### MENU NAVIGASI")

    page = st.radio(
        "Pilih halaman:",
        [
            "Dashboard",
            "Prediksi Individu",
            "Feature Importance",
            "Informasi Model"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Bengkel Koding Data Science")
    st.caption("Ujian Akhir Semester")
    st.caption("Universitas Dian Nuswantoro")


# =========================================================
# 6. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("Dashboard JobShift Predictor")

    st.markdown(
        """
        Aplikasi Machine Learning untuk memprediksi keinginan
        pindah kerja peserta pelatihan berdasarkan karakteristik
        demografi, pendidikan, pengalaman, dan faktor pekerjaan.
        """
    )

    st.divider()

    # INFORMASI MODEL
    st.subheader("Informasi Model")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Algoritma",
            value="Random Forest"
        )

    with col2:
        st.metric(
            label="Metode Optimasi",
            value="GridSearchCV"
        )

    with col3:
        st.metric(
            label="Jumlah Fitur",
            value=len(feature_columns)
        )

    st.divider()

    # PERFORMA MODEL
    st.subheader("Performa Model")

    metrics = artifact["test_metrics"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Accuracy",
            value=f"{metrics['Accuracy']:.2%}"
        )

    with col2:
        st.metric(
            label="Precision",
            value=f"{metrics['Precision (kelas 1)']:.2%}"
        )

    with col3:
        st.metric(
            label="Recall",
            value=f"{metrics['Recall (kelas 1)']:.2%}"
        )

    with col4:
        st.metric(
            label="F1-Score",
            value=f"{metrics['F1-score (kelas 1)']:.2%}"
        )

    st.caption(
        "Metrik evaluasi diperoleh dari pengujian model "
        "menggunakan data testing."
    )

    st.divider()

    # PEMETAAN PREDIKSI
    st.subheader("Kategori Hasil Prediksi")

    col1, col2 = st.columns(2)

    with col1:
        st.success("0 — Tidak Ingin Pindah Kerja")

    with col2:
        st.warning("1 — Ingin Pindah Kerja")

    st.divider()

    # TENTANG APLIKASI
    st.subheader("Tentang JobShift Predictor")

    st.markdown(
        """
        **JobShift Predictor** merupakan aplikasi prediksi
        keinginan pindah kerja yang menggunakan algoritma
        **Random Forest**.

        Model telah melalui proses **Hyperparameter Tuning**
        menggunakan GridSearchCV dengan Stratified 5-Fold
        Cross-Validation.

        Aplikasi ini menyediakan fitur prediksi individu,
        prediksi massal menggunakan file CSV, visualisasi
        Feature Importance, serta informasi model.
        """
    )




# =========================================================
# 7. PREDIKSI INDIVIDU
# =========================================================

elif page == "Prediksi Individu":

    st.title("Prediksi Individu")
    st.markdown(
        "Lengkapi informasi peserta untuk memprediksi "
        "keinginan pindah kerja."
    )

    # Mengambil pilihan kode kota dari dataset
    DATASET_PATH = BASE_DIR / "backup" / "UAS_DS_BENGKOD(3).csv"

    @st.cache_data
    def load_city_options():
        data = pd.read_csv(DATASET_PATH)
        return sorted(
            data["kode_kota"].dropna().astype(str).str.strip().unique()
        )

    try:
        city_options = load_city_options()
    except Exception:
        city_options = []

    with st.form("form_prediksi_individu"):

        # A. DEMOGRAFI
        st.subheader("A. Informasi Demografi")

        col1, col2 = st.columns(2)

        with col1:
            if city_options:
                kode_kota = st.selectbox(
                    "Kode Kota",
                    city_options,
                    index=None,
                    placeholder="Pilih kode kota"
                )
            else:
                kode_kota = st.text_input("Kode Kota")

            indeks_pembangunan_kota = st.number_input(
                "Indeks Pembangunan Kota (0–1)",
                min_value=0.0,
                max_value=1.0,
                value=0.85,
                step=0.01
            )

            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                ["Laki-laki", "Perempuan", "Lainnya"],
                index=None,
                placeholder="Pilih jenis kelamin"
            )

            status_kuliah = st.selectbox(
                "Status Kuliah",
                [
                    "Tidak kuliah",
                    "Kuliah penuh waktu",
                    "Kuliah paruh waktu"
                ],
                index=None,
                placeholder="Pilih status kuliah"
            )

        with col2:
            pendidikan = st.selectbox(
                "Pendidikan Terakhir",
                ["SD", "SMA", "S1", "S2", "S3"],
                index=None,
                placeholder="Pilih pendidikan"
            )

            jurusan = st.selectbox(
                "Jurusan",
                [
                    "STEM",
                    "Humaniora",
                    "Bisnis",
                    "Seni",
                    "Lainnya",
                    "Tanpa jurusan"
                ],
                index=None,
                placeholder="Pilih jurusan"
            )

            pengalaman_relevan = st.selectbox(
                "Memiliki Pengalaman Relevan?",
                ["Ada", "Tidak ada"],
                index=None,
                placeholder="Pilih jawaban"
            )

            lama_pengalaman_thn = st.selectbox(
                "Lama Pengalaman Kerja",
                [
                    
                    *[str(i) for i in range(0, 21)],
                    
                ],
                index=None,
                placeholder="Pilih lama pengalaman"
            )

        st.divider()

        # B. INFORMASI PEKERJAAN
        st.subheader("B. Informasi Pekerjaan")

        col1, col2 = st.columns(2)

        with col1:
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (Jumlah Karyawan)",
                [
                    "<10",
                    "Oct-49",
                    "50-99",
                    "100-500",
                    "500-999",
                    "1000-4999",
                    "5000-9999",
                    "10000+"
                ],
                format_func=lambda x: "10-49" if x == "Oct-49" else x,
                index=None,
                placeholder="Pilih ukuran perusahaan"
            )

            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan",
                [
                    "Swasta (PT)",
                    "Startup berpendanaan",
                    "Startup tahap awal",
                    "Sektor publik",
                    "LSM",
                    "Lainnya"
                ],
                index=None,
                placeholder="Pilih tipe perusahaan"
            )

            jeda_pindah_kerja_thn = st.selectbox(
                "Jeda Pindah Kerja",
                [
                    "0",
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "6"
                ],
                index=None,
                placeholder="Pilih jeda pindah kerja"
            )

            kode_departemen_asal = st.text_input(
                "Kode Departemen Asal",
                placeholder="Contoh: IT-JTM-444"
            )

        with col2:
            skor_kepuasan_kerja = st.number_input(
                "Skor Kepuasan Kerja",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=0.1
            )

            persentase_kenaikan_gaji = st.number_input(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0,
                max_value=100.0,
                value=10.0,
                step=0.1
            )

            jarak_rumah_ke_kantor_km = st.number_input(
                "Jarak Rumah ke Kantor (KM)",
                min_value=0.0,
                value=10.0,
                step=0.5
            )

            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rupiah)",
                min_value=0.0,
                value=5.0,
                step=0.1
            )

        st.divider()

        # C. INFORMASI PELATIHAN
        st.subheader("C. Informasi Pelatihan")

        col1, col2 = st.columns(2)

        with col1:
            jam_pelatihan = st.number_input(
                "Jumlah Jam Pelatihan",
                min_value=0.0,
                value=40.0,
                step=1.0
            )

            sumber_info = st.selectbox(
                "Sumber Informasi Program",
                [
                    "LinkedIn",
                    "Instagram",
                    "Teman",
                    "Website kampus",
                    "Iklan"
                ],
                index=None,
                placeholder="Pilih sumber informasi"
            )

            skor_tes_awal = st.number_input(
                "Skor Tes Awal",
                min_value=0.0,
                max_value=100.0,
                value=60.0,
                step=0.1
            )

            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Selesai",
                min_value=0,
                value=5,
                step=1
            )

        with col2:
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                [
                    "Tidak Ada",
                    "Olahraga",
                    "Relawan",
                    "Seni"
                ],
                index=None,
                placeholder="Pilih kegiatan"
            )

            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Mengakses Lowongan LinkedIn",
                [
                    "Tidak Pernah",
                    "Kadang",
                    "Sering"
                ],
                index=None,
                placeholder="Pilih frekuensi"
            )

            sertifikasi_it = st.selectbox(
                "Sertifikasi IT",
                [
                    "Tidak Ada",
                    "Data Science Bootcamp",
                    "Experiment Design Pro",
                    "SQL Performance Speci",
                    "ML Ops Foundations",
                    "NLP Engineer Basic",
                    "Cloud ETL Associate",
                    "AutoML Practitioner",
                    "Big Data Architect Li",
                    "Time Series Specialis",
                    "Applied Statistics Pr",
                    "Deep Learning Practit",
                    "Graph Analytics Cert",
                    "Computer Vision Start",
                    "Data Governance Basic",
                    "Certified Data Wrangl",
                    "Feature Store Admin",
                    "Streaming Data Engine",
                    "Data Ethics Officer",
                    "BI Dashboard Master",
                    "Python Automation Cer",
                    "Graph Analytics Cert"
                ],
                index=None,
                placeholder="Pilih sertifikasi"
            )

        st.divider()

        # D. TANGGAL PENDAFTARAN
        st.subheader("D. Tanggal Pendaftaran")

        tanggal_daftar = st.date_input(
            "Tanggal Daftar Pelatihan",
            value=datetime.date(2024, 1, 1),
            min_value=datetime.date(2020, 1, 1),
            max_value=datetime.date(2035, 12, 31)
        )

        st.caption(
            "Tanggal akan otomatis diubah menjadi tahun, "
            "bulan, dan hari untuk kebutuhan model."
        )

        st.divider()

        submitted = st.form_submit_button(
            "Prediksi Keinginan Pindah Kerja",
            type="primary",
            use_container_width=True
        )

    # PROSES PREDIKSI
    if submitted:

        categorical_inputs = {
            "kode_kota": kode_kota,
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "lama_pengalaman_thn": lama_pengalaman_thn,
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
            "sumber_info": sumber_info,
            "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "sertifikasi_it": sertifikasi_it
        }

        missing_fields = [
            name for name, value in categorical_inputs.items()
            if value is None or value == ""
        ]

        if missing_fields:
            st.warning(
                "Masih ada pilihan yang belum diisi. "
                "Silakan lengkapi seluruh dropdown terlebih dahulu."
            )

        elif not kode_departemen_asal.strip():
            st.warning("Kode Departemen Asal harus diisi.")

        else:
            input_data = {
                **categorical_inputs,
                "indeks_pembangunan_kota": indeks_pembangunan_kota,
                "jam_pelatihan": jam_pelatihan,
                "skor_tes_awal": skor_tes_awal,
                "jumlah_modul_selesai": jumlah_modul_selesai,
                "skor_kepuasan_kerja": skor_kepuasan_kerja,
                "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
                "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
                "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
                "kode_departemen_asal": kode_departemen_asal.strip(),
                "tahun_daftar": tanggal_daftar.year,
                "bulan_daftar": tanggal_daftar.month,
                "hari_daftar": tanggal_daftar.day
            }

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            try:
                prediction = model.predict(input_df)[0]

                st.divider()
                st.subheader("Hasil Prediksi")

                if prediction == 1:
                    st.warning(
                        "Peserta diprediksi INGIN PINDAH KERJA."
                    )
                else:
                    st.success(
                        "Peserta diprediksi TIDAK INGIN PINDAH KERJA."
                    )

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_df)[0]
                    classes = list(model.classes_)

                    prob_0 = probabilities[classes.index(0)]
                    prob_1 = probabilities[classes.index(1)]

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Tidak Ingin Pindah Kerja",
                            f"{prob_0:.2%}"
                        )

                    with col2:
                        st.metric(
                            "Ingin Pindah Kerja",
                            f"{prob_1:.2%}"
                        )

            except Exception as e:
                st.error(f"Terjadi kesalahan saat prediksi: {e}")



elif page == "Feature Importance":

    st.title("Feature Importance")

    st.markdown(
        """
        Visualisasi 15 fitur paling penting berdasarkan
        model Random Forest hasil Hyperparameter Tuning.
        """
    )

    st.divider()

    try:
        # Mengambil estimator Random Forest
        estimator = model.named_steps["model"]

        # Mengambil nama fitur dari preprocessing
        preprocessing = model.named_steps["preprocessing"]
        feature_names = preprocessing.get_feature_names_out()

        # Mengambil nilai feature importance
        importance_values = estimator.feature_importances_

        # Membuat DataFrame
        importance_df = pd.DataFrame({
            "Fitur": feature_names,
            "Importance": importance_values
        })

        # Mengurutkan berdasarkan importance tertinggi
        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

        # Mengambil 15 fitur teratas
        top_15 = importance_df.head(15).copy()

        # Grafik
        st.subheader("Top 15 Feature Importance")

        chart_data = top_15.sort_values(
            by="Importance",
            ascending=True
        )

        st.bar_chart(
            chart_data.set_index("Fitur")["Importance"],
            horizontal=True
        )

        st.divider()

        # Tabel detail
        st.subheader("Detail Top 15 Feature Importance")

        display_table = top_15.copy()

        display_table.index = range(1, len(display_table) + 1)
        display_table.index.name = "Peringkat"

        display_table["Importance"] = (
            display_table["Importance"].map(
                lambda x: f"{x:.6f}"
            )
        )

        st.dataframe(
            display_table,
            use_container_width=True
        )

        st.caption(
            "Nilai feature importance menunjukkan kontribusi "
            "relatif setiap fitur dalam model Random Forest. "
            "Nilai yang lebih tinggi menunjukkan tingkat "
            "kepentingan yang lebih besar, bukan hubungan sebab-akibat."
        )

    except Exception as e:
        st.error(f"Gagal menampilkan Feature Importance: {e}")



elif page == "Informasi Model":

    st.title("Informasi Model")

    st.markdown(
        """
        Halaman ini memberikan informasi mengenai algoritma,
        konfigurasi, proses pelatihan, dan evaluasi model
        Machine Learning yang digunakan dalam aplikasi.
        """
    )

    st.divider()

    # =====================================================
    # 1. INFORMASI ALGORITMA
    # =====================================================

    st.subheader("Informasi Algoritma")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Algoritma", "Random Forest")

    with col2:
        st.metric("Optimasi", "GridSearchCV")

    with col3:
        st.metric("Cross-Validation", "5-Fold")

    st.markdown(
        """
        Random Forest merupakan algoritma ensemble learning
        yang menggabungkan beberapa decision tree untuk
        menghasilkan prediksi yang lebih stabil.

        Hyperparameter tuning dilakukan menggunakan
        GridSearchCV dengan Stratified 5-Fold
        Cross-Validation dan metrik F1-Score.
        """
    )

    st.divider()

    # =====================================================
    # 2. HYPERPARAMETER TERBAIK
    # =====================================================

    st.subheader("Konfigurasi Hyperparameter Terbaik")

    st.json(artifact["best_params"])

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Best CV F1-Score",
            f"{artifact['best_cv_f1']:.4f}"
        )

    with col2:
        st.metric(
            "Jumlah Fitur Input",
            len(feature_columns)
        )

    st.divider()

    # =====================================================
    # 3. INFORMASI TARGET
    # =====================================================

    st.subheader("Informasi Target Prediksi")

    st.write(
        "**Nama Target:**",
        artifact["target_column"]
    )

    target_df = pd.DataFrame({
        "Label": list(target_mapping.keys()),
        "Keterangan": list(target_mapping.values())
    })

    st.dataframe(
        target_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # =====================================================
    # 4. EVALUASI MODEL
    # =====================================================

    st.subheader("Evaluasi Model")

    metrics = artifact["test_metrics"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.2%}"
        )

    with col2:
        st.metric(
            "Precision",
            f"{metrics['Precision (kelas 1)']:.2%}"
        )

    with col3:
        st.metric(
            "Recall",
            f"{metrics['Recall (kelas 1)']:.2%}"
        )

    with col4:
        st.metric(
            "F1-Score",
            f"{metrics['F1-score (kelas 1)']:.2%}"
        )

    st.caption(
        "Metrik evaluasi diperoleh dari pengujian model "
        "menggunakan data testing."
    )

    st.divider()

    
    # =====================================================
    # 5. TAHAPAN PREPROCESSING
    # =====================================================

    st.subheader("Tahapan Preprocessing")

    st.markdown(
        """
        Model menggunakan pipeline preprocessing untuk memastikan
        data input diproses dengan cara yang konsisten dengan
        proses pelatihan model.
        """
    )

    # 1. Pembersihan Data
    with st.expander("1. Pembersihan Data", expanded=True):
        st.markdown(
            """
            - Menghapus **5.842 baris duplikat** berdasarkan seluruh
              atribut selain `id_peserta`.
            - Menyeragamkan placeholder seperti `?`, `-`,
              `tidak diisi`, `unknown`, `n/a`, `na`, `None`,
              dan `null` menjadi missing value.
            - Dataset berkurang dari **25.000 menjadi 19.158 baris**.
            """
        )

    
    # =====================================================
    # 2. DAFTAR FITUR DAN PERHITUNGAN JUMLAH FITUR
    # =====================================================

    st.subheader("Daftar Fitur dan Perhitungan Jumlah Fitur")

    st.markdown(
        """
        Model menggunakan fitur yang merepresentasikan
        karakteristik demografi, pendidikan, pengalaman kerja,
        kondisi pekerjaan, serta aktivitas pelatihan peserta.
        """
    )

    # Daftar 26 fitur yang digunakan model
    feature_descriptions = [
        ["kode_kota", "Kode kota peserta", "Kategorikal"],
        ["indeks_pembangunan_kota", "Indeks pembangunan kota (skala 0–1)", "Numerik"],
        ["jenis_kelamin", "Jenis kelamin peserta", "Kategorikal"],
        ["pengalaman_relevan", "Memiliki pengalaman relevan (Ada/Tidak ada)", "Kategorikal"],
        ["status_kuliah", "Status perkuliahan peserta", "Kategorikal"],
        ["pendidikan", "Jenjang pendidikan peserta", "Kategorikal"],
        ["jurusan", "Bidang jurusan pendidikan", "Kategorikal"],
        ["lama_pengalaman_thn", "Total lama pengalaman kerja (tahun)", "Numerik"],
        ["ukuran_perusahaan", "Jumlah karyawan di perusahaan saat ini", "Kategorikal"],
        ["tipe_perusahaan", "Jenis perusahaan tempat bekerja saat ini", "Kategorikal"],
        ["jeda_pindah_kerja_thn", "Selisih tahun antara pekerjaan sebelumnya dan pekerjaan saat ini", "Numerik"],
        ["jam_pelatihan", "Jumlah jam pelatihan yang diselesaikan", "Numerik"],
        ["tahun_daftar", "Tahun pendaftaran pelatihan (hasil ekstraksi tanggal)", "Numerik"],
        ["bulan_daftar", "Bulan pendaftaran pelatihan (hasil ekstraksi tanggal)", "Numerik"],
        ["hari_daftar", "Hari pendaftaran pelatihan (hasil ekstraksi tanggal)", "Numerik"],
        ["sumber_info", "Sumber peserta mengetahui program", "Kategorikal"],
        ["skor_tes_awal", "Skor tes awal peserta", "Numerik"],
        ["jumlah_modul_selesai", "Jumlah modul pelatihan yang diselesaikan", "Numerik"],
        ["skor_kepuasan_kerja", "Skor kepuasan kerja peserta", "Numerik"],
        ["persentase_kenaikan_gaji", "Persentase kenaikan gaji", "Numerik"],
        ["jarak_rumah_ke_kantor_km", "Jarak rumah ke tempat kerja (km)", "Numerik"],
        ["kegiatan_ekstrakurikuler", "Kegiatan ekstrakurikuler peserta", "Kategorikal"],
        ["akses_lamaran_linkedin", "Frekuensi mengakses lowongan kerja di LinkedIn", "Kategorikal"],
        ["estimasi_gaji_bulanan_juta", "Estimasi gaji bulanan (juta Rupiah)", "Numerik"],
        ["kode_departemen_asal", "Kode departemen asal", "Kategorikal"],
        ["sertifikasi_it", "Sertifikasi IT yang dimiliki peserta", "Kategorikal"]
    ]

    feature_df = pd.DataFrame(
        feature_descriptions,
        columns=["Nama Fitur", "Keterangan", "Tipe Data"]
    )

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Total fitur yang digunakan model: {len(feature_df)} fitur."
    )

    st.divider()

    # Perhitungan jumlah fitur
    st.markdown("#### Perhitungan Jumlah Fitur")

    st.markdown(
        """
        Berdasarkan dataset awal yang memiliki 27 kolom,
        terdapat beberapa kolom yang tidak digunakan sebagai
        fitur prediktor:
        
        - `id_peserta`: ID unik peserta, hanya berfungsi sebagai identitas.
        - `sudah_ajukan_resign`: dikeluarkan karena berisiko menimbulkan target leakage.
        - `ingin_pindah_kerja`: digunakan sebagai variabel target prediksi,
          bukan sebagai fitur input.
        """
    )

    calculation_df = pd.DataFrame({
        "Tahapan": [
            "Jumlah kolom dataset awal",
            "Menghapus id_peserta",
            "Menghapus sudah_ajukan_resign",
            "Memisahkan ingin_pindah_kerja sebagai target",
            "Jumlah fitur sebelum Feature Engineering",
            "Menghapus tanggal_daftar asli",
            "Menambahkan tahun_daftar, bulan_daftar, hari_daftar",
            "Jumlah akhir fitur input model"
        ],
        "Perubahan": [
            "+27",
            "-1",
            "-1",
            "-1",
            "=24",
            "-1",
            "+3",
            "=26"
        ]
    })

    st.table(calculation_df)

    st.info(
        """
        **Kesimpulan:**

        Dari 27 kolom awal, tiga kolom dikeluarkan sehingga
        tersisa 24 fitur. Selanjutnya, satu kolom `tanggal_daftar`
        dipecah menjadi tiga fitur, yaitu `tahun_daftar`,
        `bulan_daftar`, dan `hari_daftar`.

        Dengan demikian, jumlah fitur akhir adalah:

        **24 - 1 + 3 = 26 fitur input yang digunakan model Random Forest skenario Hyperparameter Tuning.**
        """
    )


    # 3. Missing Value Imputation
    with st.expander("3. Penanganan Missing Value"):
        st.markdown(
            """
            Missing value ditangani menggunakan dua metode imputasi:

            | Jenis Fitur | Metode |
            |---|---|
            | Numerik | Median |
            | Kategorikal | Modus (*most frequent*) |

            **Alasan pemilihan:**
            - Median lebih tahan terhadap pengaruh nilai ekstrem
              dibandingkan rata-rata.
            - Modus mempertahankan nilai kategori yang paling sering
              muncul pada fitur kategorikal.

            Nilai placeholder terlebih dahulu diseragamkan menjadi
            missing value sebelum proses imputasi.
            """
        )

    # 4. Encoding
    with st.expander("4. Encoding Fitur Kategorikal"):
        st.markdown(
            """
            Fitur kategorikal ditransformasikan menggunakan
            **One-Hot Encoding**.

            Setiap kategori diubah menjadi kolom indikator bernilai
            numerik sehingga model dapat memprosesnya tanpa
            menganggap kategori nominal memiliki urutan tertentu.

            Parameter yang digunakan:
            - `handle_unknown="ignore"` agar kategori baru yang
              tidak ditemukan saat training tidak menyebabkan error.
            """
        )

    # 5. Scaling
    with st.expander("5. Feature Scaling"):
        st.markdown(
            """
            Fitur numerik distandardisasi menggunakan
            **StandardScaler**.

            StandardScaler mengubah skala fitur numerik berdasarkan
            rata-rata dan standar deviasi data training.

            Transformasi ini membantu menyamakan skala antarfitur
            numerik.
            """
        )

    # 6. Balancing
    with st.expander("6. Penanganan Imbalance Class"):
        st.markdown(
            """
            Ketidakseimbangan kelas ditangani menggunakan
            **RandomOverSampler**.

            Distribusi kelas pada data training:

            | Kondisi | Kelas 0 | Kelas 1 | Total |
            |---|---:|---:|---:|
            | Sebelum balancing | 11.504 | 3.822 | 15.326 |
            | Sesudah balancing | 11.504 | 11.504 | 23.008 |

            RandomOverSampler menyeimbangkan kelas minoritas dengan
            mengambil ulang sampel dari kelas tersebut.

            **Catatan:** balancing hanya diterapkan pada data
            training. Data testing tetap menggunakan distribusi
            aslinya.
            """
        )

    # 7. Cross Validation
    with st.expander("7. Preprocessing dalam Cross-Validation"):
        st.markdown(
            """
            Pada proses Hyperparameter Tuning, preprocessing dan
            balancing dijalankan di dalam pipeline GridSearchCV.

            Konfigurasi validasi:
            - Stratified K-Fold sebanyak **5 fold**.
            - `shuffle=True`.
            - `random_state=42`.
            - Metrik optimasi: **F1-Score**.

            Setiap training fold mempelajari imputasi, scaling,
            encoding, dan balancing secara mandiri. Validation fold
            tidak digunakan untuk mempelajari transformasi atau
            melakukan oversampling.

            Pendekatan ini membantu mencegah *data leakage*
            selama proses cross-validation.
            """
        )

    st.divider()

    st.subheader("Ringkasan Pipeline Model")

    st.markdown(
        """
        Berikut merupakan alur preprocessing dan pemodelan
        Random Forest hasil Hyperparameter Tuning.
        """
    )

    st.image(
        "flowchart_pipeline_jobshift_predictor_bw.pptx.png",
        use_container_width=True
    )

    st.caption(
        "RandomOverSampler hanya diterapkan selama proses "
        "training dan tidak digunakan saat prediksi data baru."
    )

    st.info(
        """
        Pipeline preprocessing telah disimpan bersama model
        Random Forest hasil Hyperparameter Tuning. Ketika aplikasi
        menerima data baru, imputasi, encoding, scaling, dan prediksi
        dijalankan secara otomatis. RandomOverSampler tidak
        melakukan oversampling terhadap data input saat prediksi.
        """
    )


