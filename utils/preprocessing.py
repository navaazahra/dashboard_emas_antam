"""Utilitas preprocessing data historis, klasifikasi target, dan penggabungan 4 file mentah."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import DATASET_COLUMNS
from utils.validation import read_uploaded_tabular_file


def compute_target_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung label arah pergerakan harga emas untuk observasi berikutnya (t -> t+1)
    tanpa mengubah dataframe asli.
    - Up   : Gold Price(t+1) > Gold Price(t)
    - Down : Gold Price(t+1) < Gold Price(t)
    - Flat : Gold Price(t+1) == Gold Price(t)
    Baris terakhir tidak memiliki observasi berikutnya (Target = NaN).
    """
    work = df.copy()
    work["Tanggal_dt"] = pd.to_datetime(work["Tanggal"])
    work = work.sort_values("Tanggal_dt").reset_index(drop=True)
    next_price = work["Gold Price"].shift(-1)
    diff = next_price - work["Gold Price"]

    conditions = [diff > 0, diff < 0, diff == 0]
    choices = ["Up", "Down", "Flat"]
    work["Target"] = np.select(conditions, choices, default=None)
    work["Selisih_Berikutnya"] = diff
    return work


def compute_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Menghitung ringkasan statistik dataset historis dan distribusi target Up/Down/Flat."""
    if df is None or df.empty:
        return {
            "total_rows": 0,
            "date_min": "-",
            "date_max": "-",
            "up_count": 0,
            "down_count": 0,
            "flat_count": 0,
            "binary_count": 0,
            "latest_gold_price": None,
            "min_gold_price": None,
            "max_gold_price": None,
        }

    labeled = compute_target_labels(df)
    counts = labeled["Target"].value_counts(dropna=True).to_dict()
    up_cnt = int(counts.get("Up", 0))
    down_cnt = int(counts.get("Down", 0))
    flat_cnt = int(counts.get("Flat", 0))

    return {
        "total_rows": int(len(labeled)),
        "date_min": str(labeled["Tanggal_dt"].min().strftime("%Y-%m-%d")),
        "date_max": str(labeled["Tanggal_dt"].max().strftime("%Y-%m-%d")),
        "up_count": up_cnt,
        "down_count": down_cnt,
        "flat_count": flat_cnt,
        "binary_count": up_cnt + down_cnt,
        "latest_gold_price": float(labeled["Gold Price"].iloc[-1]),
        "min_gold_price": float(labeled["Gold Price"].min()),
        "max_gold_price": float(labeled["Gold Price"].max()),
        "labeled_df": labeled,
    }


def _find_matching_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    """Mencari nama kolom berdasarkan daftar kandidat (case-insensitive)."""
    norm_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in norm_map:
            return norm_map[cand.lower()]
    for cand in candidates:
        for norm, orig in norm_map.items():
            if cand.lower() in norm:
                return orig
    return None


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Membersihkan nilai numerik yang mungkin mengandung tanda baca/spasi/titik kosong FRED."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("Rp", "", regex=False)
        .str.replace("IDR", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", "", regex=False)
        .replace({"": np.nan, ".": np.nan, "-": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _clean_single_raw_source(
    raw_df: pd.DataFrame,
    source_name: str,
    target_value_col: str,
    date_candidates: List[str],
    value_candidates: List[str],
    allow_zero: bool = False,
    keep_missing_values: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Membersihkan satu sumber data mentah menjadi dua kolom: Tanggal (datetime) & target_value_col."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    date_col = _find_matching_column(list(df.columns), date_candidates)
    val_col = _find_matching_column(list(df.columns), value_candidates)

    if date_col is None:
        raise ValueError(
            f"[{source_name}] Kolom tanggal tidak ditemukan. Kolom tersedia: {list(df.columns)}"
        )
    if val_col is None:
        raise ValueError(
            f"[{source_name}] Kolom nilai '{target_value_col}' tidak ditemukan. Kolom tersedia: {list(df.columns)}"
        )

    initial_rows = len(df)
    work = pd.DataFrame()
    parsed_dt = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
    # Simpan timestamp asli untuk urutan deduplikasi intraday (seperti ANTAM)
    work["_raw_dt"] = parsed_dt
    work["Tanggal"] = parsed_dt.dt.normalize()
    work[target_value_col] = _clean_numeric_series(df[val_col])

    invalid_dates = int(work["Tanggal"].isna().sum())
    missing_vals = int(work[target_value_col].isna().sum())

    if keep_missing_values:
        # Pertahankan baris tanggal valid (termasuk hari libur bernilai NaN) untuk penyelarasan as-of + ffill pasca-merge
        work = work.dropna(subset=["Tanggal"]).copy()
        if allow_zero:
            invalid_mask = work[target_value_col].notna() & (work[target_value_col] < 0)
        else:
            invalid_mask = work[target_value_col].notna() & (work[target_value_col] <= 0)
        non_valid_num = int(invalid_mask.sum())
        if non_valid_num > 0:
            work.loc[invalid_mask, target_value_col] = np.nan
    else:
        work = work.dropna(subset=["Tanggal", target_value_col]).copy()
        if allow_zero:
            non_valid_num = int((work[target_value_col] < 0).sum())
            work = work.loc[work[target_value_col] >= 0].copy()
        else:
            non_valid_num = int((work[target_value_col] <= 0).sum())
            work = work.loc[work[target_value_col] > 0].copy()

    work = work.sort_values("_raw_dt").reset_index(drop=True)
    duplicate_dates = int(work.duplicated(subset=["Tanggal"]).sum())
    work = work.drop_duplicates(subset=["Tanggal"], keep="last").reset_index(drop=True)
    work = work[["Tanggal", target_value_col]].sort_values("Tanggal").reset_index(drop=True)

    if work.empty:
        raise ValueError(
            f"[{source_name}] Tidak ada baris valid setelah pembersihan tanggal dan nilai numerik."
        )

    source_report = {
        "source": source_name,
        "detected_date_col": date_col,
        "detected_value_col": val_col,
        "initial_rows": int(initial_rows),
        "invalid_dates": invalid_dates,
        "missing_values": missing_vals,
        "invalid_numeric": non_valid_num,
        "duplicate_dates_removed": duplicate_dates,
        "clean_rows": int(len(work)),
        "date_min": work["Tanggal"].min().strftime("%Y-%m-%d"),
        "date_max": work["Tanggal"].max().strftime("%Y-%m-%d"),
    }
    return work, source_report


def preprocess_and_merge_raw_files(
    antam_file: Any,
    brent_file: Any,
    jisdor_file: Any,
    dff_file: Any,
    start_date_filter: Optional[str] = None,
    end_date_filter: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Memproses dan menggabungkan 4 file mentah (ANTAM, Brent, JISDOR, DFF) mengikuti
    prosedur penelitian menggunakan penyelarasan waktu Backward As-Of WAJIB dan PERMANEN
    (direction='backward', allow_exact_matches=False) agar setiap variabel makroekonomi
    selalu berasal dari tanggal sebelum observasi ANTAM (mencegah kebocoran data).
    Filter rentang tanggal bersifat opsional dan tidak mengubah metode Backward As-Of.
    """
    antam_raw = read_uploaded_tabular_file(antam_file)
    brent_raw = read_uploaded_tabular_file(brent_file)
    jisdor_raw = read_uploaded_tabular_file(jisdor_file)
    dff_raw = read_uploaded_tabular_file(dff_file)

    antam_df, rep_antam = _clean_single_raw_source(
        antam_raw,
        source_name="ANTAM (Harga Emas)",
        target_value_col="Gold Price",
        date_candidates=["Date", "Tanggal", "observation_date", "date", "tgl"],
        value_candidates=["Gold Price", "Harga", "Price", "gold_price", "ANTAM"],
        allow_zero=False,
    )
    brent_df, rep_brent = _clean_single_raw_source(
        brent_raw,
        source_name="Minyak Mentah Brent",
        target_value_col="DCOILBRENTEU",
        date_candidates=["observation_date", "Tanggal", "Date", "date"],
        value_candidates=["DCOILBRENTEU", "Brent", "Price", "Close", "Oil"],
        allow_zero=False,
        keep_missing_values=True,
    )
    jisdor_df, rep_jisdor = _clean_single_raw_source(
        jisdor_raw,
        source_name="Kurs USD/IDR JISDOR",
        target_value_col="Kurs",
        date_candidates=["Tanggal", "Date", "observation_date", "date"],
        value_candidates=["Kurs", "JISDOR", "Rate", "USD/IDR", "Value"],
        allow_zero=False,
        keep_missing_values=True,
    )
    dff_df, rep_dff = _clean_single_raw_source(
        dff_raw,
        source_name="Federal Funds Rate (DFF)",
        target_value_col="DFF",
        date_candidates=["observation_date", "Tanggal", "Date", "date"],
        value_candidates=["DFF", "Rate", "Fed", "Value"],
        allow_zero=True,
        keep_missing_values=True,
    )

    # Penyelarasan waktu WAJIB & PERMANEN pada seluruh deret ANTAM terlebih dahulu
    # agar filter rentang tanggal opsional tidak mengganggu Backward As-Of maupun ffill
    base_antam = antam_df.sort_values("Tanggal").reset_index(drop=True)
    rows_before_merge = len(base_antam)

    merged = pd.merge_asof(
        base_antam,
        brent_df.sort_values("Tanggal"),
        on="Tanggal",
        direction="backward",
        allow_exact_matches=False,
    )
    merged = pd.merge_asof(
        merged,
        jisdor_df.sort_values("Tanggal"),
        on="Tanggal",
        direction="backward",
        allow_exact_matches=False,
    )
    merged = pd.merge_asof(
        merged,
        dff_df.sort_values("Tanggal"),
        on="Tanggal",
        direction="backward",
        allow_exact_matches=False,
    )

    # Tangani hari libur pasar makroekonomi pasca-merge dengan forward-fill kronologis (tanpa data masa depan)
    for macro_col in ["DCOILBRENTEU", "Kurs", "DFF"]:
        merged[macro_col] = merged[macro_col].ffill()

    # Terapkan filter rentang tanggal opsional setelah penyelarasan Backward As-Of selesai
    if start_date_filter:
        merged = merged[merged["Tanggal"] >= pd.to_datetime(start_date_filter)]
    if end_date_filter:
        merged = merged[merged["Tanggal"] <= pd.to_datetime(end_date_filter)]
    merged = merged.reset_index(drop=True)

    na_after_merge = {
        col: int(merged[col].isna().sum())
        for col in ["DCOILBRENTEU", "Kurs", "DFF"]
    }
    rows_dropped_na = int(merged[DATASET_COLUMNS].isna().any(axis=1).sum())
    merged_clean = merged.dropna(subset=DATASET_COLUMNS).reset_index(drop=True)

    if merged_clean.empty:
        raise ValueError(
            "Hasil penggabungan kosong. Pastikan rentang tanggal keempat file saling beririsan."
        )

    merged_clean = merged_clean[DATASET_COLUMNS].copy()
    merged_clean["Tanggal"] = merged_clean["Tanggal"].dt.strftime("%Y-%m-%d")

    target_summary = compute_dataset_summary(merged_clean)

    report = {
        "alignment_method": (
            "Backward As-Of Wajib & Permanen (direction='backward', allow_exact_matches=False) — "
            "data makroekonomi selalu diambil dari tanggal sebelum observasi ANTAM sesuai metodologi penelitian."
        ),
        "sources": [rep_antam, rep_brent, rep_jisdor, rep_dff],
        "antam_rows_before_merge": int(rows_before_merge),
        "na_after_merge_by_col": na_after_merge,
        "rows_dropped_after_merge": rows_dropped_na,
        "final_rows": int(len(merged_clean)),
        "date_min": str(merged_clean["Tanggal"].iloc[0]),
        "date_max": str(merged_clean["Tanggal"].iloc[-1]),
        "up_count": target_summary["up_count"],
        "down_count": target_summary["down_count"],
        "flat_count": target_summary["flat_count"],
        "binary_count": target_summary["binary_count"],
    }
    return merged_clean, report
