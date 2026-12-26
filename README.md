# JobShift Predictor

Aplikasi Machine Learning untuk memprediksi keinginan pindah kerja peserta pelatihan berdasarkan karakteristik demografi, pendidikan, pengalaman kerja, dan faktor pekerjaan.

Aplikasi ini dikembangkan sebagai bagian dari **Ujian Akhir Semester (UAS) Bengkel Koding Data Science**, Program Studi Teknik Informatika, Universitas Dian Nuswantoro.

**Live Demo:** [JobShift Predictor](https://jobshift-predictor-kxstmws8nmsc4gd3kwcvus.streamlit.app/)

**Repository:** [GitHub - streamlit-prediksi-pindah-kerja](https://github.com/faisalrizqin/streamlit-prediksi-pindah-kerja)

---

## 1. Deskripsi Proyek

JobShift Predictor merupakan aplikasi prediksi berbasis Machine Learning yang digunakan untuk memperkirakan apakah seorang peserta memiliki keinginan untuk pindah kerja atau tidak.

Prediksi dilakukan berdasarkan sejumlah karakteristik peserta, seperti jenis kelamin, pendidikan, pengalaman kerja, kondisi pekerjaan, kepuasan kerja, dan informasi lainnya.

Model yang digunakan adalah **Random Forest Classifier** dengan optimasi hyperparameter menggunakan **GridSearchCV** dan validasi silang 5-fold.

Aplikasi dikembangkan menggunakan Python dan Streamlit sehingga dapat diakses melalui browser desktop maupun perangkat mobile.

## 2. Fitur Aplikasi

Aplikasi JobShift Predictor memiliki empat halaman utama:

### Dashboard
Menampilkan ringkasan informasi model dan performa evaluasi, meliputi:
- Algoritma yang digunakan.
- Metode optimasi.
- Jumlah fitur input.
- Accuracy.
- Precision.
- Recall.
- F1-Score.

### Prediksi Individu
Memungkinkan pengguna memasukkan karakteristik peserta secara manual untuk memperoleh hasil prediksi keinginan pindah kerja.

Hasil prediksi terdiri dari:
- **0 — Tidak ingin pindah kerja**
- **1 — Ingin pindah kerja**

### Feature Importance
Menampilkan 15 fitur terpenting berdasarkan nilai feature importance dari model Random Forest dalam bentuk grafik dan tabel.

### Informasi Model
Menyediakan informasi mengenai:
- Algoritma dan konfigurasi hyperparameter.
- Target prediksi.
- Daftar dan deskripsi fitur.
- Perhitungan jumlah fitur input.
- Tahapan preprocessing.
- Evaluasi model.
- Ringkasan pipeline Machine Learning.

## 3. Dataset

Dataset yang digunakan adalah dataset Bengkel Koding Data Science untuk UAS.

Dataset awal terdiri dari:
- 25.000 baris data.
- 27 kolom.

Setelah proses pembersihan data, sebanyak 5.842 baris duplikat dihapus sehingga tersisa 19.158 baris data.

Dataset digunakan untuk membangun model prediksi dengan target:

| Nilai | Keterangan |
|---|---|
| 0 | Tidak ingin pindah kerja |
| 1 | Ingin pindah kerja |

## 4. Metodologi

Pengembangan model dilakukan melalui beberapa tahapan:

1. **Exploratory Data Analysis (EDA)**  
   Memahami karakteristik dataset, distribusi data, missing value, duplikasi, dan hubungan antarfitur.

2. **Data Preprocessing**  
   Melakukan pembersihan data, penanganan missing value, transformasi data, dan seleksi fitur.

3. **Feature Engineering**  
   Melakukan parsing fitur numerik dan ekstraksi kolom tanggal menjadi tahun, bulan, dan hari.

4. **Penanganan Imbalance Class**  
   Menggunakan RandomOverSampler untuk menyeimbangkan distribusi kelas pada data training.

5. **Modeling**  
   Melakukan pelatihan dan evaluasi beberapa algoritma Machine Learning.

6. **Hyperparameter Tuning**  
   Menggunakan GridSearchCV dengan StratifiedKFold 5-fold dan F1-Score sebagai metrik optimasi.

7. **Deployment**  
   Mengimplementasikan model terbaik ke dalam aplikasi Streamlit.

## 5. Preprocessing Pipeline

Model menggunakan pipeline preprocessing agar transformasi data dapat diterapkan secara konsisten saat training dan prediksi.

| Jenis Fitur | Tahapan |
|---|---|
| Numerik | SimpleImputer (Median) |
| Numerik | StandardScaler |
| Kategorikal | SimpleImputer (Most Frequent) |
| Kategorikal | OneHotEncoder |
| Data Training | RandomOverSampler |

Pipeline menggunakan ColumnTransformer untuk menggabungkan hasil preprocessing fitur numerik dan kategorikal.

RandomOverSampler hanya diterapkan pada data training, bukan pada data testing maupun data baru saat prediksi.

Parameter preprocessing dipelajari dari data training dan digunakan kembali ketika memproses data testing maupun data baru.

## 6. Model dan Hyperparameter Tuning

Algoritma yang digunakan pada aplikasi adalah **Random Forest Classifier** dengan konfigurasi hyperparameter terbaik hasil GridSearchCV.

Konfigurasi terbaik:

| Hyperparameter | Nilai |
|---|---|
| n_estimators | 100 |
| max_depth | None |
| min_samples_split | 10 |
| min_samples_leaf | 1 |
| random_state | 42 |

Konfigurasi validasi silang:
- Metode: StratifiedKFold
- Jumlah fold: 5
- Shuffle: True
- Random state: 42
- Scoring: F1-Score

## 7. Evaluasi Model

Berdasarkan hasil pengujian menggunakan data testing, diperoleh performa sebagai berikut:

| Metrik | Hasil |
|---|---:|
| Accuracy | 84,99% |
| Precision | 70,83% |
| Recall | 67,64% |
| F1-Score | 69,20% |

Model Random Forest hasil Hyperparameter Tuning dipilih sebagai model yang digunakan pada aplikasi berdasarkan hasil evaluasi pengujian.

## 8. Teknologi yang Digunakan

- **Python** — bahasa pemrograman.
- **Pandas** — manipulasi dan analisis data.
- **NumPy** — komputasi numerik.
- **Scikit-learn** — preprocessing, modeling, evaluasi, dan hyperparameter tuning.
- **Imbalanced-learn** — penanganan ketidakseimbangan kelas menggunakan RandomOverSampler.
- **Joblib** — penyimpanan dan pemuatan model.
- **Streamlit** — pengembangan aplikasi web.
- **GitHub** — version control dan penyimpanan source code.
- **Streamlit Community Cloud** — deployment aplikasi.

## 9. Struktur Repository

```text
streamlit-prediksi-pindah-kerja/
│
├── app.py
├── random_forest_tuning_streamlit.joblib
├── pipeline_model_jobshift_predictor_bw.pptx.png
├── requirements.txt
├── README.md
├── .gitignore
│
└── backup/
    ├── bengkod_ds_uas_v10.ipynb
    └── UAS_DS_BENGKOD(3).csv
```

Keterangan:
- `app.py`: source code aplikasi Streamlit.
- `random_forest_tuning_streamlit.joblib`: model Machine Learning beserta pipeline preprocessing.
- `pipeline_model_jobshift_predictor_bw.pptx.png`: visualisasi alur pipeline model.
- `requirements.txt`: daftar dependensi Python.
- `backup/`: notebook dan dataset yang digunakan selama pengembangan.

## 10. Instalasi dan Menjalankan Aplikasi

### Persyaratan
- Python 3.10
- Git

### Clone Repository

```bash
git clone https://github.com/faisalrizqin/streamlit-prediksi-pindah-kerja.git
```

Masuk ke direktori proyek:

```bash
cd streamlit-prediksi-pindah-kerja
```

### Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment pada Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Instalasi Dependensi

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi dapat diakses melalui browser pada alamat:

```text
http://localhost:8501
```

## 11. Deployment

Aplikasi dideploy menggunakan Streamlit Community Cloud yang terhubung langsung dengan repository GitHub.

Setiap perubahan pada branch `main` dapat digunakan untuk memperbarui aplikasi melalui mekanisme deployment Streamlit Cloud.

**Link Aplikasi:** [JobShift Predictor](https://jobshift-predictor-kxstmws8nmsc4gd3kwcvus.streamlit.app/)

---

## 12. Informasi Pengembang

**Proyek:** JobShift Predictor  
**Mata Kuliah:** Bengkel Koding Data Science  
**Program Studi:** Teknik Informatika  
**Universitas:** Universitas Dian Nuswantoro

---

*Developed as a final semester project for Bengkel Koding Data Science.*