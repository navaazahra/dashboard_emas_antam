"""Konfigurasi terpusat untuk Dashboard Skripsi Prediksi Arah Pergerakan Harga Emas ANTAM."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# File penelitian asli (READ-ONLY — jangan pernah ditimpa atau dihapus)
ORIGINAL_DATASET_PATH = BASE_DIR / "dataset_gabungan_bersih.csv"
EXPERIMENT_EXCEL_PATH = BASE_DIR / "hasil_eksperimen_jaic.xlsx"
MODEL_DIR = BASE_DIR / "semua_model"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Direktori data aplikasi & aset
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "dashboard_emas.db"
CSS_PATH = ASSETS_DIR / "style.css"

# Informasi Penelitian
RESEARCH_TITLE = (
    "Analisis Kontribusi Variabel Makroekonomi terhadap Prediksi Arah "
    "Pergerakan Harga Emas ANTAM Menggunakan Random Forest dan XGBoost"
)
RESEARCH_SHORT_TITLE = "Prediksi Arah Harga Emas ANTAM"

# Kolom standar dataset gabungan (internal — jangan diubah)
DATASET_COLUMNS = ["Tanggal", "Gold Price", "DCOILBRENTEU", "Kurs", "DFF"]
NUMERIC_COLUMNS = ["Gold Price", "DCOILBRENTEU", "Kurs", "DFF"]

# Label tampilan & ekspor untuk Data Historis (satuan terlihat jelas)
HISTORIS_DISPLAY_HEADERS = {
    "Tanggal": "Tanggal",
    "Gold Price": "Gold Price (Rp/gram)",
    "DCOILBRENTEU": "Harga Minyak Brent (USD/barel)",
    "Kurs": "Kurs JISDOR (Rp/USD)",
    "DFF": "Federal Funds Rate (DFF) (%)",
}

# Rentang wajar validasi input berdasarkan acuan historis dataset pelatihan
# (Gold Price: 775.000–3.168.000 | Brent: 9,12–138,21 | Kurs: 13.612–18.171 | DFF: 0,0400–5,3300)
VALIDATION_BOUNDS = {
    "Gold Price": {"min": 100000.0, "max": 10000000.0},
    "DCOILBRENTEU": {"min": 1.0, "max": 300.0},
    "Kurs": {"min": 5000.0, "max": 35000.0},
    "DFF": {"min": 0.0, "max": 20.0},
}

# Label tampilan ramah pengguna untuk setiap fitur
FEATURE_METADATA = {
    "Gold Price": {
        "label": "Harga Emas ANTAM (Gold Price)",
        "unit": "Rp / gram",
        "format": "Rp {:,.0f}",
        "min_val": 100000.0,
        "max_val": 20000000.0,
        "step": 1000.0,
        "default": 1700000.0,
        "help": "Harga emas ANTAM 1 gram dalam Rupiah (IDR).",
    },
    "DCOILBRENTEU": {
        "label": "Harga Minyak Mentah Brent (DCOILBRENTEU)",
        "unit": "USD / barel",
        "format": "${:,.2f}",
        "min_val": 0.01,
        "max_val": 500.0,
        "step": 0.1,
        "default": 75.0,
        "help": "Harga minyak mentah Brent dunia dalam USD per barel (FRED: DCOILBRENTEU).",
    },
    "Kurs": {
        "label": "Nilai Tukar USD/IDR JISDOR (Kurs)",
        "unit": "Rp / USD",
        "format": "Rp {:,.2f}",
        "min_val": 1000.0,
        "max_val": 100000.0,
        "step": 10.0,
        "default": 16000.0,
        "help": "Kurs referensi Jakarta Interbank Spot Dollar Rate (JISDOR) Bank Indonesia.",
    },
    "DFF": {
        "label": "Federal Funds Effective Rate (DFF)",
        "unit": "%",
        "format": "{:.2f}%",
        "min_val": 0.0,
        "max_val": 30.0,
        "step": 0.05,
        "default": 4.33,
        "help": "Suku bunga acuan efektif Bank Sentral AS / The Fed dalam persen (%).",
    },
}

# Definisi skenario (harus persis sama dengan urutan fitur saat training di metadata.pkl)
SCENARIOS = {
    "S1": {
        "code": "S1",
        "name": "Skenario 1",
        "label": "Skenario 1: Gold Price",
        "features": ["Gold Price"],
        "description": "Baseline — hanya menggunakan variabel harga emas ANTAM (1 gram).",
    },
    "S2": {
        "code": "S2",
        "name": "Skenario 2",
        "label": "Skenario 2: Gold Price + DCOILBRENTEU",
        "features": ["Gold Price", "DCOILBRENTEU"],
        "description": "Menambahkan harga minyak mentah Brent terhadap baseline.",
    },
    "S3": {
        "code": "S3",
        "name": "Skenario 3",
        "label": "Skenario 3: Gold Price + DCOILBRENTEU + Kurs",
        "features": ["Gold Price", "DCOILBRENTEU", "Kurs"],
        "description": "Menambahkan nilai tukar USD/IDR JISDOR.",
    },
    "S4": {
        "code": "S4",
        "name": "Skenario 4",
        "label": "Skenario 4: Gold Price + DCOILBRENTEU + Kurs + DFF",
        "features": ["Gold Price", "DCOILBRENTEU", "Kurs", "DFF"],
        "description": "Model lengkap dengan seluruh variabel makroekonomi (termasuk DFF).",
    },
}

ALGORITHMS = {
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
}

# Pemetaan kelas XGBoost sesuai aturan penelitian: Down = 0, Up = 1
CLASS_MAPPING = {0: "Down", 1: "Up"}
INVERSE_CLASS_MAPPING = {"Down": 0, "Up": 1}

# Sheet Excel hasil eksperimen (hasil_eksperimen_jaic.xlsx)
EXCEL_SHEETS = {
    "evaluasi": "Evaluasi Model",
    "confusion_matrix": "Confusion Matrix",
    "permutation": "Permutation Importance",
    "baseline": "Baseline",
}

# Palet warna desain analitik keuangan (Putih, Navy, Aksen Emas)
COLORS = {
    "navy_dark": "#0F2537",
    "navy": "#1B365D",
    "navy_light": "#2C5282",
    "slate": "#475569",
    "muted": "#64748B",
    "bg": "#F7F9FC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "gold": "#C59B27",
    "gold_soft": "#F6EED5",
    "up": "#15803D",
    "up_soft": "#DCFCE7",
    "down": "#B91C1C",
    "down_soft": "#FEE2E2",
    "flat": "#64748B",
    "flat_soft": "#F1F5F9",
}
