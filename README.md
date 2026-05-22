# 🌦️ Pemodelan Deteksi Cuaca — Data-Driven Approach

> **Laporan Teknis Final — Mata Kuliah Sains Data**
> Universitas Siliwangi 2026 | Kelompok 14 — Kelas D Informatika 2024

---

## 👥 Anggota Kelompok

| Nama | NIM | Kelas |
|------|-----|-------|
| Ilham Sutiyoso Sutoyoso | 247006111085 | C |
| M. Azka Haikal | 247006111087 | D |
| Muhammad Abilnur | 247006111099 | D |
| Mohammad Rizal Ramadan | 247006111112 | D |
| Hildan Abdul Hakim | 247006111116 | D |
| Kamal Fadilarahman | 247006111122 | D |

---

## 📋 Deskripsi Proyek

Proyek ini membangun sistem klasifikasi kondisi cuaca menggunakan pendekatan machine learning berbasis data nyata. Dua model dibandingkan — **Random Forest** dan **Logistic Regression** — untuk mengklasifikasikan cuaca ke dalam 4 kelas: **Sunny, Rainy, Cloudy, dan Snowy**.

Proyek ini terdiri dari dua komponen utama:
- **Notebook** — eksplorasi data, preprocessing, pemodelan, dan evaluasi lengkap
- **Dashboard Streamlit** — visualisasi interaktif dan prediksi cuaca real-time

---

## 📁 Struktur Folder

```
project/
├── Deteksi_Cuaca_Kelompok14_updated.ipynb   # Notebook analisis lengkap
├── dashboard_cuaca_updated.py               # Dashboard interaktif Streamlit
├── requirements.txt                         # Daftar dependensi Python
├── README.md                                # Dokumentasi ini
└── dataset/
    ├── weather_classification_data-1.csv    # Dataset Kaggle (13.200 baris)
    ├── climate_data-1.csv                   # Dataset BMKG (589.265 baris)
    ├── station_detail.csv                   # Metadata 192 stasiun BMKG
    └── province_detail-1.csv               # Data 34 provinsi Indonesia
```

---

## 🗂️ Dataset

### 1. Weather Classification Data (Kaggle)
| Info | Detail |
|------|--------|
| Ukuran | 13.200 baris × 11 kolom |
| Sumber | Kaggle |
| Target | `Weather Type` (Sunny, Rainy, Cloudy, Snowy) |

**Kolom:**
- `Temperature` — Suhu udara (°C)
- `Humidity` — Kelembaban relatif (%)
- `Wind Speed` — Kecepatan angin (knot)
- `Precipitation (%)` — Persentase curah hujan
- `Cloud Cover` — Tutupan awan (clear, partly cloudy, cloudy, overcast)
- `Atmospheric Pressure` — Tekanan atmosfer (hPa)
- `UV Index` — Indeks UV (0–14)
- `Season` — Musim (Spring, Summer, Autumn, Winter)
- `Visibility (km)` — Jarak pandang (km)
- `Location` — Lokasi (Inland, Coastal, Mountain)
- `Weather Type` — Label kelas cuaca *(target)*

### 2. Climate Data — BMKG Indonesia
| Info | Detail |
|------|--------|
| Ukuran | 589.265 baris × 12 kolom |
| Sumber | BMKG (Badan Meteorologi, Klimatologi, dan Geofisika) |
| Cakupan | 173 stasiun aktif, data harian mulai 2010 |

### 3. Station Detail
| Info | Detail |
|------|--------|
| Ukuran | 192 baris × 7 kolom |
| Isi | Nama stasiun, koordinat (lat/lon), region, provinsi |

### 4. Province Detail
| Info | Detail |
|------|--------|
| Ukuran | 34 baris × 2 kolom |
| Isi | ID dan nama 34 provinsi Indonesia |

---

## ⚙️ Instalasi & Menjalankan Proyek

### Prasyarat
- Python 3.9 atau lebih baru
- pip

### Langkah 1 — Clone / Download Proyek
Pastikan semua file sudah berada dalam satu folder dengan struktur seperti di atas. Letakkan keempat file CSV ke dalam subfolder `dataset/`.

### Langkah 2 — Install Dependensi

```bash
pip install -r requirements.txt
```

### Langkah 3a — Jalankan Notebook

```bash
jupyter notebook "Deteksi_Cuaca_Kelompok14_updated.ipynb"
```

Atau dengan JupyterLab:

```bash
jupyter lab
```

### Langkah 3b — Jalankan Dashboard Streamlit

```bash
streamlit run dashboard_cuaca_updated.py
```

Dashboard akan terbuka otomatis di browser pada `http://localhost:8501`

---

## 📦 Dependensi

| Library | Versi Minimum | Kegunaan |
|---------|--------------|---------|
| `streamlit` | ≥ 1.32.0 | Dashboard interaktif |
| `pandas` | ≥ 2.0.0 | Manipulasi data |
| `numpy` | ≥ 1.24.0 | Komputasi numerik |
| `scikit-learn` | ≥ 1.3.0 | Model machine learning |
| `plotly` | ≥ 5.18.0 | Visualisasi interaktif |
| `matplotlib` | ≥ 3.7.0 | Visualisasi statis |
| `seaborn` | ≥ 0.12.0 | Visualisasi statistik |
| `joblib` | ≥ 1.3.0 | Simpan & muat model |
| `notebook` | ≥ 7.0.0 | Jupyter Notebook |
| `ipywidgets` | ≥ 8.0.0 | Widget interaktif notebook |

---

## 🤖 Model Machine Learning

### Alur Pemodelan

```
Dataset CSV → Preprocessing → Feature Engineering → Train/Test Split (80:20)
                                                           │
                                              ┌────────────┴────────────┐
                                              ▼                         ▼
                                       Random Forest           Logistic Regression
                                              │                         │
                                              └────────────┬────────────┘
                                                           ▼
                                                    Evaluasi & Perbandingan
```

### Preprocessing
- Rename & normalisasi nama kolom
- Pengecekan dan penanganan missing values
- Winsorization outlier (IQR, clip 1%–99%)
- Label Encoding untuk fitur kategorikal (`Cloud_Cover`, `Season`, `Location`)
- StandardScaler untuk Logistic Regression

### Fitur yang Digunakan (10 fitur)
`Temperature`, `Humidity`, `Wind_Speed`, `Precipitation`, `Atmospheric_Pressure`, `UV_Index`, `Visibility`, `Cloud_Cover_Enc`, `Season_Enc`, `Location_Enc`

---

## 📊 Fitur Dashboard

| Halaman | Isi |
|---------|-----|
| 🏠 Beranda & Overview | KPI accuracy, distribusi kelas, preview dataset |
| 📊 Eksplorasi Data (EDA) | Boxplot, scatter plot, heatmap korelasi, distribusi musim & lokasi |
| 🤖 Evaluasi Model | Tabel & chart perbandingan RF vs LR (Accuracy, Precision, Recall, F1, AUC-ROC) |
| 📈 AUC-ROC Curve | Kurva ROC per kelas cuaca |
| 🔬 Feature Importance | Ranking kontribusi fitur pada Random Forest |
| 🔲 Confusion Matrix | Visualisasi confusion matrix berdampingan |
| 🎯 Prediksi Interaktif | Input manual parameter cuaca → prediksi real-time |
| 🇮🇩 Data Iklim BMKG | Visualisasi data iklim harian BMKG Indonesia |

---

## 📚 Referensi

- Breiman, L. (2001). *Random forests*. Machine Learning, 45(1), 5–32.
- BMKG. (2024). *Data Iklim Harian Stasiun BMKG Indonesia*. https://dataonline.bmkg.go.id
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (2nd ed.). O'Reilly Media.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python*. JMLR, 12, 2825–2830.
- Kaggle Inc. (2023). *Weather Classification Dataset*. https://www.kaggle.com

---

> *Proyek ini dibuat sebagai bagian dari Laporan Teknis Final Mata Kuliah Sains Data,*
> *Program Studi Informatika, Fakultas Teknik, Universitas Siliwangi 2026.*
