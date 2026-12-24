# Dashboard Prediksi Arah Pergerakan Harga Emas ANTAM

Aplikasi dashboard interaktif berbasis **Streamlit dan Python** untuk mendukung penelitian:

> **“Analisis Kontribusi Variabel Makroekonomi terhadap Prediksi Arah Pergerakan Harga Emas ANTAM Menggunakan Random Forest dan XGBoost.”**

---

## Ringkasan Penelitian

- **Variabel Input**:
  - `Gold Price` — Harga emas ANTAM 1 gram (`Rp/gram`)
  - `DCOILBRENTEU` — Harga minyak mentah Brent (`USD/barel`, sumber: FRED)
  - `Kurs` — Nilai tukar USD/IDR JISDOR (`Rp/USD`, sumber: Bank Indonesia)
  - `DFF` — Federal Funds Effective Rate (`%`, sumber: FRED)
- **Target Klasifikasi Biner**:
  - `Up` (`1`): Harga emas meningkat pada observasi berikutnya.
  - `Down` (`0`): Harga emas menurun pada observasi berikutnya.
  - Kelas `Flat` dikeluarkan dari dataset pemodelan sesuai rancangan penelitian.
- **Dataset & Skema Pembagian Kronologis** (lihat [metadata.json](semua_model/metadata.json)):
  - Dataset gabungan bersih: `2.284` baris (`03-01-2020` s.d. `14-08-2026`).
  - Pembagian data kronologis dengan tanggal batas `07-04-2025`:
    - Data latih: `1.379` observasi (`03-01-2020` s.d. `04-04-2025`).
    - Data uji: `395` observasi (`07-04-2025` s.d. `13-08-2026`).
- **Hasil Eksperimen**: Disimpan *read-only* pada [hasil_eksperimen_jaic.xlsx](hasil_eksperimen_jaic.xlsx) yang memuat 4 sheet (`Evaluasi Model`, `Confusion Matrix`, `Permutation Importance`, dan `Baseline`).

---

## Struktur Project

```text
06_DASHBOARD/
├── .streamlit/
│   └── config.toml                             # Tema visual & pengaturan navigasi Streamlit
├── app.py                                      # Entry point aplikasi Streamlit
├── config.py                                   # Konfigurasi path, skenario, validasi, warna
├── requirements.txt                            # Daftar dependensi Python
├── README.md                                   # Dokumentasi aplikasi
├── dataset_gabungan_bersih.csv                 # Dataset gabungan bersih penelitian (read-only)
├── hasil_eksperimen_jaic.xlsx                  # Hasil Evaluasi, CM, Permutation Importance, & Baseline (read-only)
├── semua_model/
│   └── metadata.json                           # Metadata fitur skenario & split kronologis (model .pkl lokal di-ignore Git)
├── notebooks/
│   ├── eksperimen_rf_xgboost_emas_antam.ipynb  # Notebook eksperimen utama (preprocessing, training RF & XGBoost, evaluasi, Permutation Importance)
│   └── tuning_dan_uji_signifikansi_jaic.ipynb  # Notebook validasi tambahan (walk-forward hyperparameter tuning, uji McNemar, & analisis pergeseran distribusi)
├── database/
│   └── db.py                                   # Modul SQLite (tabel data_historis & riwayat_prediksi)
├── pages/
│   ├── dashboard.py                            # Menu 1: Ringkasan penelitian, KPI, tren, & ringkasan performa + Baseline
│   ├── data_historis.py                        # Menu 2: CRUD SQLite, filtered export CSV/Excel, Upload Gabungan & 4 File Mentah
│   ├── prediksi.py                             # Menu 3: Prediksi interaktif 8 kombinasi model (RF & XGBoost × S1–S4)
│   ├── evaluasi.py                             # Menu 4: Evaluasi 8 eksperimen, Baseline Mayoritas, & Confusion Matrix dari Excel
│   ├── kontribusi_fitur.py                     # Menu 5: Permutation Importance XGBoost S3 & S4
│   └── riwayat_prediksi.py                     # Menu 6: Riwayat prediksi tersimpan di SQLite
├── utils/
│   ├── formatting.py                           # Formatting & parsing tanggal (DD-MM-YYYY), angka lokal Indonesia, & ekspor CSV/Excel
│   ├── model_loader.py                         # Loader model .pkl, inferensi, & pembaca 4 sheet Excel
│   ├── preprocessing.py                        # Label target & penggabungan 4 file mentah (Backward As-Of wajib)
│   ├── ui_helpers.py                           # Komponen UI (header & KPI card)
│   ├── validation.py                           # Validasi CRUD (acuan rentang historis), upload CSV/Excel, & input prediksi
│   └── visualization.py                        # Grafik interaktif Plotly (format lokal Indonesia)
├── data/
│   └── .gitkeep                                # Lokasi database SQLite lokal dashboard_emas.db (terbentuk otomatis, di-ignore Git)
└── assets/
    └── style.css                               # Gaya visual dashboard analitik keuangan
```

---

## Fitur Utama

1. **Dashboard**: Ringkasan penelitian, KPI jumlah data & distribusi kelas (`Up`, `Down`, `Flat`), grafik tren harga emas ANTAM interaktif, distribusi target, dan ringkasan performa 8 eksperimen beserta **Baseline Mayoritas**.
2. **Data Historis**:
   - CRUD penuh terhadap SQLite (`Create`, `Read`, `Update`, `Delete` dengan konfirmasi), pencarian (`DD-MM-YYYY`, `MM-YYYY`, angka), filter rentang tanggal, dan pagination.
   - Validasi rentang kewajaran nilai berbasis acuan historis dataset pelatihan (menolak nilai tidak wajar seperti `DFF = 300`, nilai negatif, atau nol untuk harga/kurs).
   - **Filtered Export CSV & Excel (`.xlsx`)**: Mengekspor seluruh baris yang sesuai filter & pencarian aktif dengan 5 header ber-satuan (`Tanggal`, `Gold Price (Rp/gram)`, `Harga Minyak Brent (USD/barel)`, `Kurs JISDOR (Rp/USD)`, `Federal Funds Rate (DFF) (%)`) dan lebar kolom otomatis pada Excel.
   - **Upload Dataset Gabungan** (CSV/Excel) & **Upload Dataset Mentah (4 File)** dengan penyelarasan waktu **Backward As-Of wajib & permanen** (`direction="backward"`, `allow_exact_matches=False`), filter rentang tanggal opsional, preview laporan, serta konfirmasi tambahan khusus mode `replace`.
   - **Standar Lokal Indonesia**: Tanggal ditampilkan dalam format `DD-MM-YYYY` (disimpan internal `YYYY-MM-DD`) dan angka menggunakan pemisah ribuan titik (`.`) serta desimal koma (`,`), misalnya `1.700.000`, `16.000`, `75,32`, `4,3300`.
3. **Prediksi**: Form dinamis untuk 2 algoritma (`Random Forest`, `XGBoost`) × 4 skenario (`S1`–`S4`) menggunakan model `.pkl` hasil pelatihan (urutan fitur sesuai training, pemetaan XGBoost `Down = 0` dan `Up = 1`), probabilitas `predict_proba`, *disclaimer* non-investasi, dan pencatatan otomatis ke SQLite.
4. **Evaluasi Model**: Membaca langsung sheet `Evaluasi Model`, `Baseline`, dan `Confusion Matrix` dari [hasil_eksperimen_jaic.xlsx](hasil_eksperimen_jaic.xlsx) tanpa perhitungan ulang, menampilkan tabel 8 eksperimen + Baseline Mayoritas, grafik perbandingan per metrik maupun gabungan, dan 8 Confusion Matrix interaktif.
5. **Kontribusi Fitur**: Membaca langsung sheet `Permutation Importance` (XGBoost S3 & S4), menampilkan grafik *Mean ± Std*, tabel lengkap, serta interpretasi kontribusi prediktif asosiatif (bukan hubungan sebab-akibat).
6. **Riwayat Prediksi**: Pencatatan otomatis ke SQLite dilengkapi pencarian, filter, unduh CSV, dan hapus dengan konfirmasi.

---

## Dependensi

Disarankan menggunakan **Python 3.11 atau 3.13**. Daftar lengkap paket tersedia pada [requirements.txt](requirements.txt):

- `streamlit>=1.38.0` — Framework antarmuka dashboard web
- `pandas>=2.2.0` & `numpy>=1.26.0` — Pengolahan data & penyelarasan waktu
- `scikit-learn==1.6.1` — Kompatibilitas deserialisasi model Random Forest
- `xgboost>=2.1.0` — Inferensi model XGBoost
- `joblib>=1.4.0` — Pemuatan file model `.pkl`
- `plotly>=5.22.0` — Grafik interaktif
- `openpyxl>=3.1.5` — Pembacaan Excel hasil eksperimen & ekspor `.xlsx`
- `sqlite3` *(bawaan Python)* — Penyimpanan data historis & riwayat prediksi lokal

---

## Cara Menjalankan Aplikasi

### 1. Instalasi Baru (Dari Clone Repositori GitHub)

```powershell
git clone https://github.com/navaazahra/dashboard_emas_antam.git
cd dashboard_emas_antam
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

*(Pada macOS/Linux, aktifkan virtual environment dengan `source .venv/bin/activate`.)*

### 2. Menjalankan Ulang (Jika `.venv` Sudah Terpasang di Lokal)

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Aplikasi akan berjalan secara default pada `http://localhost:8501`. Database SQLite (`data/dashboard_emas.db`) otomatis terbentuk dan terisi dari `dataset_gabungan_bersih.csv` saat pertama kali dijalankan.

---

## Keterbatasan Akses Dataset, Model, dan Batasan Penggunaan

1. **Keterbatasan Akses Dataset Mentah**:
   - Repositori ini menyertakan `dataset_gabungan_bersih.csv` yang bersumber dari data pasar publik (harga emas ANTAM, minyak mentah Brent FRED `DCOILBRENTEU`, kurs referensi JISDOR Bank Indonesia, dan Federal Funds Effective Rate FRED `DFF`).
   - Keempat file data mentah awal (*raw*) tidak disertakan di repositori publik. Pengguna yang ingin menguji fitur **Upload Dataset Mentah (4 File)** dapat mengunduh data mentah secara mandiri dari masing-masing penyedia data publik resmi (Logam Mulia ANTAM, FRED St. Louis Fed, dan Bank Indonesia).
2. **Keterbatasan Akses Model `.pkl`**:
   - Demi keamanan distribusi berkas biner (*pickle*) dan efisiensi ukuran repositori publik, delapan file model terlatih (`semua_model/random_forest_S1..S4.pkl` dan `semua_model/xgboost_S1..S4.pkl`) **tidak disertakan** di GitHub.
   - Tanpa file `.pkl` tersebut, menu **Dashboard**, **Data Historis**, **Evaluasi Model**, **Kontribusi Fitur**, dan **Riwayat Prediksi** tetap dapat dijalankan sepenuhnya.
   - Untuk mengaktifkan menu **Prediksi**, reproduksi kedelapan file `.pkl` dengan menjalankan notebook [eksperimen_rf_xgboost_emas_antam.ipynb](notebooks/eksperimen_rf_xgboost_emas_antam.ipynb) lalu letakkan kedelapan file `.pkl` hasil ekspor tersebut ke dalam folder `semua_model/`. Pastikan versi `scikit-learn==1.6.1` sesuai `requirements.txt`.
3. **Database Lokal & Mode Read-Only**:
   - File database `data/dashboard_emas.db` tidak dipublikasikan ke GitHub dan dibuat terpisah pada komputer lokal pengguna.
   - Dashboard membaca `dataset_gabungan_bersih.csv`, `hasil_eksperimen_jaic.xlsx`, dan model `.pkl` secara *read-only* serta tidak melakukan pelatihan ulang otomatis ketika data di SQLite diubah.
4. **Disclaimer Akademik**:
   - Seluruh hasil prediksi dan analisis pada dashboard ini disusun semata-mata untuk kepentingan penelitian akademik dan **bukan merupakan rekomendasi investasi maupun nasihat keuangan**.
