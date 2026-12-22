"""Utilitas validasi data historis, file upload, dan input prediksi."""

from __future__ import annotations

from functools import lru_cache
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    DATASET_COLUMNS,
    FEATURE_METADATA,
    HISTORIS_DISPLAY_HEADERS,
    NUMERIC_COLUMNS,
    ORIGINAL_DATASET_PATH,
    VALIDATION_BOUNDS,
)
from utils.formatting import (
    format_feature_value_id,
    parse_date_to_iso,
    parse_number_id,
)

_EXPORT_HEADER_TO_INTERNAL = {
    display_name.lower(): internal_name
    for internal_name, display_name in HISTORIS_DISPLAY_HEADERS.items()
}

_FALLBACK_HISTORICAL_RANGES = {
    "Gold Price": (775000.0, 3168000.0),
    "DCOILBRENTEU": (9.12, 138.21),
    "Kurs": (13612.0, 18171.0),
    "DFF": (0.04, 5.33),
}


@lru_cache(maxsize=1)
def get_historical_reference_ranges() -> Dict[str, Tuple[float, float]]:
    """
    Membaca rentang nilai historis (min, max) tiap variabel dari dataset asli penelitian
    secara read-only sebagai acuan deteksi nilai tidak wajar.
    """
    try:
        if ORIGINAL_DATASET_PATH.exists():
            df = pd.read_csv(ORIGINAL_DATASET_PATH)
            return {
                col: (float(df[col].min()), float(df[col].max()))
                for col in NUMERIC_COLUMNS
                if col in df.columns
            }
    except Exception:
        pass
    return dict(_FALLBACK_HISTORICAL_RANGES)


def _check_variable_bounds(col: str, num: float) -> Optional[str]:
    """
    Memeriksa kewajaran nilai numerik terhadap aturan dasar (> 0 / >= 0) dan
    rentang wajar yang mengacu pada rentang historis dataset pelatihan.
    Mengembalikan pesan error Bahasa Indonesia jika tidak valid, atau None jika valid.
    """
    display_name = HISTORIS_DISPLAY_HEADERS.get(col, col)
    if col in ("Gold Price", "DCOILBRENTEU", "Kurs") and num <= 0:
        return f"Nilai {display_name} harus lebih besar dari 0."
    if col == "DFF" and num < 0:
        return f"Nilai {display_name} tidak boleh bernilai negatif."

    bounds = VALIDATION_BOUNDS.get(col)
    if bounds is None:
        return None

    min_allowed = float(bounds["min"])
    max_allowed = float(bounds["max"])
    hist_ranges = get_historical_reference_ranges()
    hist_min, hist_max = hist_ranges.get(col, (min_allowed, max_allowed))

    if num < min_allowed or num > max_allowed:
        val_str = format_feature_value_id(col, num, with_unit=(col == "DFF"))
        min_str = format_feature_value_id(col, min_allowed, with_unit=(col == "DFF"))
        max_str = format_feature_value_id(col, max_allowed, with_unit=(col == "DFF"))
        hmin_str = format_feature_value_id(col, hist_min, with_unit=(col == "DFF"))
        hmax_str = format_feature_value_id(col, hist_max, with_unit=(col == "DFF"))
        if col == "DFF":
            return (
                f"Nilai {display_name} sebesar {val_str} tidak wajar untuk satuan persen dan "
                f"berada di luar rentang yang diperbolehkan ({min_str} s.d. {max_str}; "
                f"acuan historis dataset pelatihan: {hmin_str} s.d. {hmax_str})."
            )
        return (
            f"Nilai {display_name} sebesar {val_str} tidak wajar dan berada di luar rentang "
            f"yang diperbolehkan ({min_str} s.d. {max_str}; acuan historis dataset pelatihan: "
            f"{hmin_str} s.d. {hmax_str})."
        )
    return None


def get_out_of_training_range_warnings(cleaned_values: Dict[str, Any]) -> List[str]:
    """
    Mengembalikan peringatan non-pemblokir jika nilai masih dalam batas wajar namun
    berada di luar rentang historis dataset pelatihan asli.
    """
    warnings: List[str] = []
    hist_ranges = get_historical_reference_ranges()
    for col in NUMERIC_COLUMNS:
        if col not in cleaned_values:
            continue
        num = float(cleaned_values[col])
        hist_min, hist_max = hist_ranges.get(col, (None, None))
        if hist_min is not None and (num < hist_min or num > hist_max):
            display_name = HISTORIS_DISPLAY_HEADERS.get(col, col)
            val_str = format_feature_value_id(col, num, with_unit=(col == "DFF"))
            hmin_str = format_feature_value_id(col, hist_min, with_unit=(col == "DFF"))
            hmax_str = format_feature_value_id(col, hist_max, with_unit=(col == "DFF"))
            warnings.append(
                f"Catatan: {display_name} ({val_str}) berada di luar rentang historis dataset "
                f"pelatihan ({hmin_str} s.d. {hmax_str}), namun masih dalam batas wajar sehingga tetap disimpan."
            )
    return warnings

_RE_DMY_STR = re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{4}$")


def validate_single_record(
    tanggal: Any,
    gold_price: Any,
    dcoilbrenteu: Any,
    kurs: Any,
    dff: Any,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """
    Memvalidasi satu baris input CRUD data historis.
    Mendukung input tanggal DD-MM-YYYY / objek date dan angka berformat Indonesia
    (contoh: 1.700.000, 16.000, 75,32, 4,3300), lalu mengonversinya ke tipe internal
    (YYYY-MM-DD dan float standar).
    """
    errors: List[str] = []

    parsed_date: Optional[str] = None
    try:
        parsed_date = parse_date_to_iso(tanggal)
    except ValueError as exc:
        errors.append(str(exc))

    values = {
        "Gold Price": gold_price,
        "DCOILBRENTEU": dcoilbrenteu,
        "Kurs": kurs,
        "DFF": dff,
    }
    cleaned_nums: Dict[str, float] = {}

    for col, raw_val in values.items():
        display_name = HISTORIS_DISPLAY_HEADERS.get(col, col)
        try:
            num = parse_number_id(raw_val, field_name=display_name)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        bound_err = _check_variable_bounds(col, num)
        if bound_err:
            errors.append(bound_err)
        else:
            cleaned_nums[col] = num

    if errors:
        return False, errors, None

    return (
        True,
        [],
        {
            "Tanggal": parsed_date,
            "Gold Price": cleaned_nums["Gold Price"],
            "DCOILBRENTEU": cleaned_nums["DCOILBRENTEU"],
            "Kurs": cleaned_nums["Kurs"],
            "DFF": cleaned_nums["DFF"],
        },
    )


def read_uploaded_tabular_file(uploaded_file: Any) -> pd.DataFrame:
    """Membaca file CSV atau Excel (.xlsx/.xls) dari Streamlit UploadedFile atau path."""
    filename = getattr(uploaded_file, "name", str(uploaded_file)).lower()
    if filename.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin1")
    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file, engine="openpyxl")
    else:
        raise ValueError(
            "Format file tidak didukung. Harap unggah file berformat .csv atau .xlsx."
        )


def _parse_tabular_date_series(series: pd.Series) -> pd.Series:
    """
    Mem-parsing kolom tanggal dari CSV/Excel secara fleksibel:
    mendukung YYYY-MM-DD, DD-MM-YYYY (lokal Indonesia), maupun format Excel/US lainnya.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")

    as_str = series.astype(str).str.strip()
    non_empty = as_str[as_str.ne("") & as_str.ne("nan") & as_str.ne("None")]
    if not non_empty.empty:
        # Jika mayoritas berformat DD-MM-YYYY (dengan tanda '-' dan bukan YYYY-MM-DD)
        dmy_dash = non_empty.str.match(r"^\d{2}-\d{2}-\d{4}$").mean()
        if dmy_dash >= 0.8:
            return pd.to_datetime(as_str, format="%d-%m-%Y", errors="coerce")

    return pd.to_datetime(series, format="mixed", errors="coerce")


def _parse_tabular_numeric_series(series: pd.Series) -> pd.Series:
    """
    Mem-parsing kolom numerik pada file CSV/Excel (mendukung format standar internasional
    seperti '67.05' maupun format lokal Indonesia seperti '1.700.000' atau '75,32').
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    def _convert_cell(val: Any) -> float:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return np.nan
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", ".", "-"):
            return np.nan
        s_clean = s.replace("Rp", "").replace("IDR", "").replace("$", "").replace("%", "").replace(" ", "")
        # Jika hanya titik tunggal dengan 1-2 digit desimal (format CSV internasional: 67.05, 1.55)
        if "." in s_clean and "," not in s_clean:
            parts = s_clean.split(".")
            if len(parts) == 2 and len(parts[1]) != 3:
                try:
                    return float(s_clean)
                except ValueError:
                    return np.nan
        # Jika koma ribuan format US (contoh: 1,700,000 atau 13,895.50)
        if "," in s_clean and re.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$", s_clean):
            try:
                return float(s_clean.replace(",", ""))
            except ValueError:
                return np.nan
        # Format lokal Indonesia (1.700.000, 16.000, 75,32, 4,3300) atau angka polos
        try:
            return parse_number_id(s_clean)
        except ValueError:
            try:
                return float(s_clean)
            except ValueError:
                return np.nan

    return series.apply(_convert_cell)


def validate_combined_dataset(
    raw_df: pd.DataFrame,
    drop_missing: bool = True,
    deduplicate_dates: bool = True,
) -> Tuple[bool, List[str], Dict[str, Any], Optional[pd.DataFrame]]:
    """
    Memvalidasi dataset gabungan (CSV/Excel) sebelum disimpan ke SQLite.
    Memeriksa nama & struktur kolom, format tanggal, tipe numerik, missing value, dan duplikasi.
    """
    errors: List[str] = []
    report: Dict[str, Any] = {
        "initial_rows": len(raw_df),
        "found_columns": list(raw_df.columns),
        "missing_columns": [],
        "extra_columns": [],
        "invalid_date_rows": 0,
        "missing_value_counts": {},
        "total_missing_rows": 0,
        "duplicate_date_rows": 0,
        "non_positive_rows": 0,
        "final_rows": 0,
        "date_min": None,
        "date_max": None,
    }

    if raw_df is None or raw_df.empty:
        return False, ["File yang diunggah kosong dan tidak memiliki baris data."], report, None

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Terima juga header hasil ekspor ber-satuan dengan memetakannya kembali ke nama kolom internal
    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low in _EXPORT_HEADER_TO_INTERNAL and _EXPORT_HEADER_TO_INTERNAL[low] not in df.columns:
            rename_map[col] = _EXPORT_HEADER_TO_INTERNAL[low]
    if rename_map:
        df = df.rename(columns=rename_map)

    missing_cols = [c for c in DATASET_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in DATASET_COLUMNS]
    report["missing_columns"] = missing_cols
    report["extra_columns"] = extra_cols

    if missing_cols:
        errors.append(
            "Kolom wajib tidak ditemukan: "
            + ", ".join(missing_cols)
            + ". Kolom yang diharapkan: "
            + ", ".join(DATASET_COLUMNS)
            + "."
        )
        return False, errors, report, None

    df = df[DATASET_COLUMNS].copy()

    parsed_dates = _parse_tabular_date_series(df["Tanggal"])
    invalid_dates = int(parsed_dates.isna().sum())
    report["invalid_date_rows"] = invalid_dates
    df["Tanggal"] = parsed_dates

    for col in NUMERIC_COLUMNS:
        df[col] = _parse_tabular_numeric_series(df[col])

    missing_counts = {col: int(df[col].isna().sum()) for col in DATASET_COLUMNS}
    report["missing_value_counts"] = missing_counts
    missing_row_mask = df[DATASET_COLUMNS].isna().any(axis=1)
    report["total_missing_rows"] = int(missing_row_mask.sum())

    if report["total_missing_rows"] > 0:
        if drop_missing:
            df = df.loc[~missing_row_mask].copy()
        else:
            errors.append(
                f"Terdapat {report['total_missing_rows']} baris dengan nilai kosong atau format tidak valid."
            )

    non_pos_mask = (
        (df["Gold Price"] <= 0)
        | (df["DCOILBRENTEU"] <= 0)
        | (df["Kurs"] <= 0)
        | (df["DFF"] < 0)
    )
    report["non_positive_rows"] = int(non_pos_mask.sum())
    if report["non_positive_rows"] > 0:
        if drop_missing:
            df = df.loc[~non_pos_mask].copy()
        else:
            errors.append(
                f"Terdapat {report['non_positive_rows']} baris dengan nilai numerik tidak wajar (<= 0 atau DFF < 0)."
            )

    df = df.sort_values("Tanggal").reset_index(drop=True)
    dup_count = int(df.duplicated(subset=["Tanggal"]).sum())
    report["duplicate_date_rows"] = dup_count
    if dup_count > 0:
        if deduplicate_dates:
            df = df.drop_duplicates(subset=["Tanggal"], keep="last").reset_index(drop=True)
        else:
            errors.append(f"Terdapat {dup_count} baris dengan tanggal duplikat.")

    if df.empty:
        errors.append("Tidak ada baris valid yang tersisa setelah proses validasi.")
        return False, errors, report, None

    df["Tanggal"] = df["Tanggal"].dt.strftime("%Y-%m-%d")
    report["final_rows"] = len(df)
    report["date_min"] = str(df["Tanggal"].iloc[0])
    report["date_max"] = str(df["Tanggal"].iloc[-1])

    is_valid = len(errors) == 0
    return is_valid, errors, report, df if is_valid else None


def validate_prediction_inputs(
    feature_names: List[str],
    values: Dict[str, Any],
) -> Tuple[bool, List[str], Dict[str, float]]:
    """
    Memvalidasi input fitur prediksi (mendukung string format angka Indonesia
    seperti '1.700.000', '16.000', '75,32', '4,3300') dan mengonversinya menjadi
    float numerik standar sebelum diteruskan ke model Machine Learning.
    """
    errors: List[str] = []
    cleaned: Dict[str, float] = {}

    for feat in feature_names:
        meta = FEATURE_METADATA.get(feat, {})
        label = meta.get("label", feat)
        if feat not in values or values[feat] is None or str(values[feat]).strip() == "":
            errors.append(f"Input '{label}' wajib diisi.")
            continue
        try:
            num = parse_number_id(values[feat], field_name=label)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        bound_err = _check_variable_bounds(feat, num)
        if bound_err:
            errors.append(bound_err)
        else:
            cleaned[feat] = num

    return len(errors) == 0, errors, cleaned
