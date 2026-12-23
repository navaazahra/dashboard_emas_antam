# Dashboard Skripsi: Prediksi Arah Pergerakan Harga Emas ANTAM

Aplikasi dashboard interaktif berbasis **Streamlit dan Python** untuk mendukung penelitian skripsi:

> **“Analisis Kontribusi Variabel Makroekonomi terhadap Prediksi Arah Pergerakan Harga Emas ANTAM Menggunakan Random Forest dan XGBoost.”**

---

## Ringkasan Penelitian

- **Variabel Input**:
  - `Gold Price` — Harga emas ANTAM 1 gram (Rp/gram)
  - `DCOILBRENTEU` — Harga minyak mentah Brent (USD/barel)
  - `Kurs` — Nilai tukar USD/IDR JISDOR Bank Indonesia (Rp/USD)
  - `DFF` — Federal Funds Effective Rate (%)
- **Target Klasifikasi Biner**:
  - `Up` (1): Harga emas meningkat pada observasi berikutnya.
  - `Down` (0): Harga emas menurun pada observasi berikutnya.
  - Kelas `Flat` dikeluarkan dari dataset pemodelan sesuai rancangan penelitian.
- **Dataset Final Penelitian**: 2.284 baris (`2020-01-03` s.d. `2026-08-14`) dengan 1.775 observasi pemodelan biner (`Up`: 929, `Down`: 846) dan 508 observasi `Flat`.
- **Model Tersimpan**: 8 model `.pkl` (Random Forest S1–S4 dan XGBoost S1–S4) beserta `metadata.pkl` pada folder `semua_model/`.

---

## Struktur Project

```text
06_DASHBOARD/
├── .streamlit/
│   └── config.toml
├── app.py                        # Entry point aplikasi Streamlit
├── config.py                     # Konfigurasi path, skenario, warna, metadata
├── requirements.txt              # Daftar dependensi Python
├── README.md                     # Dokumentasi aplikasi
├── dataset_gabungan_bersih.csv   # Dataset asli penelitian (read-only)
├── hasil_eksperimen_jaic.xlsx    # Hasil evaluasi, CM, baseline, & permutation importance terbaru (read-only)
├── semua_model/                  # metadata.json (+ tempat 8 model .pkl lokal yang di-ignore Git; dapat direproduksi dari notebooks/)
├── notebooks/
│   └── eksperimen_rf_xgboost_emas_antam.ipynb  # Notebook Google Colab (preprocessing, training RF & XGBoost, evaluasi, Permutation Importance)
├── backup_v1/                    # Arsip file eksperimen & model versi sebelumnya (di-ignore Git)
├── database/
│   └── db.py                     # Modul SQLite (data_historis & riwayat_prediksi)
├── pages/
│   ├── dashboard.py              # Menu 1: Ringkasan penelitian, KPI, tren & performa
│   ├── data_historis.py          # Menu 2: CRUD SQLite + Upload Gabungan & 4 File Mentah
│   ├── prediksi.py               # Menu 3: Prediksi interaktif 8 kombinasi model
│   ├── evaluasi.py               # Menu 4: Evaluasi model (Excel asli) + Confusion Matrix
│   ├── kontribusi_fitur.py       # Menu 5: Permutation Importance RF & XGBoost
│   └── riwayat_prediksi.py       # Menu 6: Riwayat prediksi tersimpan di SQLite
├── utils/
│   ├── formatting.py             # Formatting & parsing tanggal (DD-MM-YYYY) & angka lokal Indonesia
│   ├── model_loader.py           # Loader model .pkl, inferensi, & pembaca Excel
│   ├── preprocessing.py          # Label target & penggabungan 4 file (Backward As-Of wajib)
│   ├── ui_helpers.py             # Komponen UI (header, KPI card)
│   ├── validation.py             # Validasi CRUD, upload CSV/Excel, dan input prediksi
│   └── visualization.py          # Grafik interaktif Plotly (format lokal Indonesia)
├── data/
│   └── dashboard_emas.db         # Database SQLite (terbentuk otomatis)
└── assets/
    └── style.css                 # Gaya visual dashboard analitik keuangan
```

---

## Fitur Utama

1. **Dashboard**: Ringkasan penelitian, KPI jumlah data & kelas (`Up`, `Down`, `Flat`), grafik tren harga emas ANTAM interaktif, distribusi kelas, dan ringkasan performa 8 eksperimen.
2. **Data Historis**:
   - CRUD penuh terhadap SQLite (`Create`, `Read`, `Update`, `Delete` dengan konfirmasi), pencarian, filter rentang tanggal, pagination, validasi input, dan ekspor CSV.
   - **Upload Dataset Gabungan** (CSV/Excel) dengan validasi struktur kolom, tipe numerik, tanggal, missing value, duplikasi, dan preview sebelum disimpan.
   - **Upload Dataset Mentah (4 File)** (ANTAM, Brent, JISDOR, DFF) dengan preprocessing & penyelarasan waktu *backward as-of* wajib dan permanen (`direction="backward"`, `allow_exact_matches=False`), filter rentang tanggal opsional, serta laporan preprocessing sebelum disetujui untuk disimpan.
   - **Standar Lokal Indonesia**: Seluruh tanggal tampilan menggunakan format `DD-MM-YYYY` (disimpan internal `YYYY-MM-DD`) dan seluruh angka tampilan/input menggunakan pemisah ribuan titik (`.`) serta desimal koma (`,`) — contoh `1.700.000`, `16.000`, `75,32`, `4,3300` — dengan konversi otomatis ke float standar sebelum masuk ke SQLite maupun model Machine Learning.
3. **Prediksi**: Form dinamis untuk 2 algoritma × 4 skenario menggunakan model `.pkl` asli (urutan fitur sesuai training, XGBoost `Down=0, Up=1`), lengkap dengan probabilitas estimasi dan *disclaimer* non-investasi.
4. **Evaluasi Model**: Membaca langsung sheet `Evaluasi Model` dari `hasil_eksperimen_skripsi.xlsx` tanpa perubahan, menampilkan tabel 8 eksperimen, grafik perbandingan, dan Confusion Matrix setiap eksperimen.
5. **Kontribusi Fitur**: Membaca sheet `Permutation RF` dan `Permutation XGBoost`, menampilkan grafik *Mean ± Std*, tabel lengkap, dan interpretasi kontribusi prediktif (bukan kausalitas).
6. **Riwayat Prediksi**: Pencatatan otomatis ke SQLite dilengkapi pencarian, filter, ekspor CSV, dan hapus dengan konfirmasi.

---

## Cara Menjalankan Aplikasi

### 1. Gunakan Virtual Environment (Disarankan — Python 3.13 / 3.11)

Jika virtual environment `.venv` sudah tersedia di folder project:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Atau jalankan langsung tanpa aktivasi:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 2. Instalasi Baru (Jika Belum Ada Environment)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

> **Catatan Model `.pkl` & Kompatibilitas**: Demi praktik keamanan dan efisiensi ukuran repositori publik, delapan file biner model (`semua_model/*.pkl`) tidak disertakan pada GitHub dan dapat direproduksi sepenuhnya dengan menjalankan notebook [eksperimen_rf_xgboost_emas_antam.ipynb](notebooks/eksperimen_rf_xgboost_emas_antam.ipynb) lalu menempatkan kedelapan file `.pkl` tersebut ke folder `semua_model/`. Model Random Forest dilatih dengan `scikit-learn==1.6.1`. Gunakan versi sesuai `requirements.txt` agar deserialisasi model berjalan optimal tanpa peringatan versi.
