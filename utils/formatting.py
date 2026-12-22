"""Modul terpusat untuk formatting dan parsing tanggal (DD-MM-YYYY) serta angka lokal Indonesia."""

from __future__ import annotations

import io
import math
import re
from datetime import date, datetime
from typing import Any, Optional, Union

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from config import DATASET_COLUMNS, HISTORIS_DISPLAY_HEADERS

DATE_INPUT_FORMAT = "DD-MM-YYYY"

_RE_DD_MM_YYYY = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$")
_RE_YYYY_MM_DD = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
_RE_THOUSAND_DOTS = re.compile(r"^\d{1,3}(\.\d{3})+$")
_RE_PLAIN_DIGITS = re.compile(r"^\d+$")


# =============================================================================
# FORMAT & PARSING TANGGAL (Tampilan: DD-MM-YYYY | Internal: YYYY-MM-DD)
# =============================================================================


def format_date_id(value: Any) -> str:
    """Mengonversi tanggal (YYYY-MM-DD / date / datetime / Timestamp) ke format DD-MM-YYYY."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return "-"
        return value.strftime("%d-%m-%Y")
    if isinstance(value, datetime):
        return value.strftime("%d-%m-%Y")
    if isinstance(value, date):
        return value.strftime("%d-%m-%Y")

    text = str(value).strip()
    if not text or text == "-":
        return "-"

    iso = parse_date_to_iso(text)
    dt = datetime.strptime(iso, "%Y-%m-%d")
    return dt.strftime("%d-%m-%Y")


def format_datetime_id(value: Any) -> str:
    """Mengonversi timestamp YYYY-MM-DD HH:MM:SS ke DD-MM-YYYY HH:MM:SS."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return "-"
        return value.strftime("%d-%m-%Y %H:%M:%S")
    if isinstance(value, datetime):
        return value.strftime("%d-%m-%Y %H:%M:%S")

    text = str(value).strip()
    if not text or text == "-":
        return "-"

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text, fmt)
            return dt.strftime("%d-%m-%Y %H:%M:%S") if " " in fmt else dt.strftime("%d-%m-%Y")
        except ValueError:
            continue

    dt = pd.to_datetime(text, errors="coerce")
    if pd.isna(dt):
        return text
    return dt.strftime("%d-%m-%Y %H:%M:%S")


def parse_date_to_iso(value: Any) -> str:
    """
    Mem-parsing input tanggal (objek date/datetime, DD-MM-YYYY, atau YYYY-MM-DD)
    menjadi string standar internal YYYY-MM-DD.
    """
    if value is None:
        raise ValueError("Tanggal wajib diisi.")
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Tanggal tidak valid.")
        return value.strftime("%Y-%m-%d")
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")

    text = str(value).strip()
    if not text:
        raise ValueError("Tanggal wajib diisi.")

    # Prioritaskan DD-MM-YYYY / DD/MM/YYYY agar input lokal Indonesia tidak tertukar bulan & hari
    m_dmy = _RE_DD_MM_YYYY.match(text)
    if m_dmy:
        day_i, month_i, year_i = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        dt = date(year_i, month_i, day_i)
        return dt.strftime("%Y-%m-%d")

    # Format ISO YYYY-MM-DD / YYYY/MM/DD
    m_ymd = _RE_YYYY_MM_DD.match(text)
    if m_ymd:
        year_i, month_i, day_i = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        dt = date(year_i, month_i, day_i)
        return dt.strftime("%Y-%m-%d")

    # Fallback fleksibel (mis. timestamp CSV/Excel)
    parsed = pd.to_datetime(text, format="mixed", errors="coerce")
    if pd.isna(parsed):
        raise ValueError("Format tanggal tidak valid. Gunakan format DD-MM-YYYY (contoh: 15-08-2026).")
    return parsed.strftime("%Y-%m-%d")


# =============================================================================
# FORMAT ANGKA INDONESIA (Titik = ribuan, Koma = desimal)
# =============================================================================


def format_number_id(
    value: Optional[Union[int, float, np.number]],
    decimals: int = 2,
    signed: bool = False,
) -> str:
    """Memformat angka ke standar lokal Indonesia ('.' ribuan, ',' desimal)."""
    if value is None:
        return "-"
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return "-"

    sign_prefix = ""
    if signed:
        if num > 0:
            sign_prefix = "+"
        elif num < 0:
            sign_prefix = "-"
    elif num < 0:
        sign_prefix = "-"

    abs_num = abs(num)
    raw = f"{abs_num:,.{decimals}f}"
    # Tukar ',' (ribuan US) -> '.' dan '.' (desimal US) -> ','
    formatted = raw.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{sign_prefix}{formatted}"


def format_int_id(value: Optional[Union[int, float, np.number]]) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik (contoh: 2.284)."""
    if value is None:
        return "-"
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return "-"
    return format_number_id(round(num), decimals=0)


def format_gold_price(
    value: Optional[Union[int, float, np.number]],
    with_prefix: bool = False,
) -> str:
    """Gold Price: angka rupiah tanpa desimal dengan pemisah ribuan titik (contoh: 1.700.000)."""
    formatted = format_int_id(value)
    if formatted == "-":
        return "-"
    return f"Rp {formatted}" if with_prefix else formatted


def format_kurs(
    value: Optional[Union[int, float, np.number]],
    with_prefix: bool = False,
) -> str:
    """
    Kurs JISDOR: pemisah ribuan titik; pertahankan angka desimal jika tersedia pada data sumber.
    Contoh: 16000 -> '16.000'; 16000.25 -> '16.000,25'; 16000.5 -> '16.000,50'.
    """
    if value is None:
        return "-"
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return "-"

    if abs(num - round(num)) < 1e-9:
        formatted = format_number_id(round(num), decimals=0)
    else:
        # Pertahankan hingga 4 desimal tanpa nol berlebih, minimal 2 desimal jika pecahan
        raw_dec = f"{abs(num):.4f}".split(".")[1].rstrip("0")
        dec_places = max(2, len(raw_dec))
        formatted = format_number_id(num, decimals=dec_places)

    return f"Rp {formatted}" if with_prefix else formatted


def format_brent(value: Optional[Union[int, float, np.number]]) -> str:
    """DCOILBRENTEU: dua angka desimal dengan koma (contoh: 75,32)."""
    return format_number_id(value, decimals=2)


def format_dff(
    value: Optional[Union[int, float, np.number]],
    with_suffix: bool = False,
) -> str:
    """DFF: empat angka desimal dengan koma (contoh: 4,3300)."""
    formatted = format_number_id(value, decimals=4)
    if formatted == "-":
        return "-"
    return f"{formatted}%" if with_suffix else formatted


def format_feature_value_id(
    feature_name: str,
    value: Optional[Union[int, float, np.number]],
    with_unit: bool = False,
) -> str:
    """Formatter terpusat berdasarkan nama variabel penelitian."""
    if feature_name == "Gold Price":
        return format_gold_price(value, with_prefix=with_unit)
    if feature_name == "Kurs":
        return format_kurs(value, with_prefix=with_unit)
    if feature_name == "DCOILBRENTEU":
        base = format_brent(value)
        return f"USD {base}" if (with_unit and base != "-") else base
    if feature_name == "DFF":
        return format_dff(value, with_suffix=with_unit)
    return format_number_id(value, decimals=4)


def format_metric_id(
    value: Optional[Union[int, float, np.number]],
    decimals: int = 4,
    signed: bool = False,
) -> str:
    """Memformat metrik evaluasi / permutation importance dengan koma desimal Indonesia."""
    return format_number_id(value, decimals=decimals, signed=signed)


def format_percent_id(
    value: Optional[Union[int, float, np.number]],
    decimals: int = 2,
) -> str:
    """Memformat nilai persen (0–100) dengan koma desimal Indonesia (contoh: 64,45%)."""
    formatted = format_number_id(value, decimals=decimals)
    return f"{formatted}%" if formatted != "-" else "-"


# =============================================================================
# PARSING ANGKA INDONESIA -> FLOAT STANDAR INTERNAL
# =============================================================================


def parse_number_id(raw_value: Any, field_name: str = "Angka") -> float:
    """
    Mem-parsing input angka berformat Indonesia ('.' ribuan, ',' desimal) menjadi float standar.
    Contoh:
      - '1.700.000' -> 1700000.0
      - '16.000'    -> 16000.0
      - '16.000,50' -> 16000.5
      - '75,32'     -> 75.32
      - '4,3300'    -> 4.33
      - '1700000'   -> 1700000.0
    Menolak format ambigu/keliru dengan pesan Bahasa Indonesia yang jelas.
    """
    if raw_value is None:
        raise ValueError(f"Nilai {field_name} tidak boleh kosong.")

    if isinstance(raw_value, (int, float, np.number)) and not isinstance(raw_value, bool):
        num = float(raw_value)
        if math.isnan(num) or math.isinf(num):
            raise ValueError(f"Nilai {field_name} harus berupa angka yang valid.")
        return num

    text = str(raw_value).strip()
    if not text:
        raise ValueError(f"Nilai {field_name} tidak boleh kosong.")

    # Bersihkan prefix/suffix mata uang atau persen yang umum diketik pengguna
    cleaned = (
        text.replace("Rp", "")
        .replace("rp", "")
        .replace("IDR", "")
        .replace("USD", "")
        .replace("$", "")
        .replace("%", "")
        .replace(" ", "")
        .strip()
    )
    if not cleaned:
        raise ValueError(f"Nilai {field_name} tidak boleh kosong.")

    sign = 1.0
    if cleaned[0] in ("+", "-"):
        if cleaned[0] == "-":
            sign = -1.0
        cleaned = cleaned[1:]

    if not cleaned or not re.match(r"^[0-9.,]+$", cleaned):
        raise ValueError(
            f"Format {field_name} ('{text}') tidak valid. Gunakan angka dengan titik (.) "
            "untuk ribuan dan koma (,) untuk desimal (contoh: 1.700.000 atau 75,32)."
        )

    has_dot = "." in cleaned
    has_comma = "," in cleaned

    if has_dot and has_comma:
        # Format Indonesia: titik ribuan harus sebelum koma desimal, koma hanya boleh satu
        if cleaned.count(",") > 1:
            raise ValueError(
                f"Format {field_name} ('{text}') tidak valid: koma desimal tidak boleh lebih dari satu."
            )
        int_part, dec_part = cleaned.split(",")
        if not dec_part or not _RE_PLAIN_DIGITS.match(dec_part):
            raise ValueError(
                f"Format {field_name} ('{text}') tidak valid: bagian desimal setelah koma harus berupa angka."
            )
        if not (_RE_THOUSAND_DOTS.match(int_part) or _RE_PLAIN_DIGITS.match(int_part)):
            raise ValueError(
                f"Format {field_name} ('{text}') tidak valid: pemisah ribuan titik (.) harus tiap 3 digit "
                "(contoh: 1.700.000 atau 16.000,50)."
            )
        normalized = f"{int_part.replace('.', '')}.{dec_part}"
        val = sign * float(normalized)
    elif has_comma:
        if cleaned.count(",") > 1:
            raise ValueError(
                f"Format {field_name} ('{text}') tidak valid: koma desimal hanya boleh satu (contoh: 75,32)."
            )
        int_part, dec_part = cleaned.split(",")
        if not int_part or not dec_part or not _RE_PLAIN_DIGITS.match(int_part) or not _RE_PLAIN_DIGITS.match(dec_part):
            raise ValueError(
                f"Format {field_name} ('{text}') tidak valid. Gunakan format seperti 75,32 atau 4,3300."
            )
        val = sign * float(f"{int_part}.{dec_part}")
    elif has_dot:
        # Di format Indonesia, titik hanya valid sebagai pemisah ribuan (kelipatan 3 digit)
        if _RE_THOUSAND_DOTS.match(cleaned):
            val = sign * float(cleaned.replace(".", ""))
        else:
            raise ValueError(
                f"Format {field_name} ('{text}') tidak sesuai standar lokal Indonesia. "
                "Gunakan titik (.) hanya untuk pemisah ribuan (contoh: 1.700.000 atau 16.000) "
                "dan koma (,) untuk desimal (contoh: 75,32 atau 4,3300)."
            )
    else:
        val = sign * float(cleaned)

    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Nilai {field_name} harus berupa angka yang valid.")
    return val


def format_historis_df_for_display(
    df: pd.DataFrame,
    include_id: bool = True,
) -> pd.DataFrame:
    """Menyiapkan salinan DataFrame data historis dengan header ber-satuan, tanggal DD-MM-YYYY, dan angka Indonesia."""
    out = pd.DataFrame()
    if include_id and "id" in df.columns:
        out["ID"] = df["id"].astype(int)

    out[HISTORIS_DISPLAY_HEADERS["Tanggal"]] = df["Tanggal"].apply(format_date_id)
    out[HISTORIS_DISPLAY_HEADERS["Gold Price"]] = df["Gold Price"].apply(
        lambda x: format_gold_price(x, with_prefix=False)
    )
    out[HISTORIS_DISPLAY_HEADERS["DCOILBRENTEU"]] = df["DCOILBRENTEU"].apply(format_brent)
    out[HISTORIS_DISPLAY_HEADERS["Kurs"]] = df["Kurs"].apply(
        lambda x: format_kurs(x, with_prefix=False)
    )
    out[HISTORIS_DISPLAY_HEADERS["DFF"]] = df["DFF"].apply(
        lambda x: format_dff(x, with_suffix=False)
    )
    return out


def export_historis_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Mengekspor Data Historis ke CSV dengan header tampilan ber-satuan,
    tanggal DD-MM-YYYY, dan nilai numerik standar (float/int) agar akurat.
    """
    work = df[DATASET_COLUMNS].copy()
    work["Tanggal"] = work["Tanggal"].apply(format_date_id)
    work = work.rename(columns=HISTORIS_DISPLAY_HEADERS)
    return work.to_csv(index=False).encode("utf-8-sig")


def export_historis_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """
    Mengekspor Data Historis ke file Excel (.xlsx) dengan:
    - Header ber-satuan sesuai standar tampilan dashboard.
    - Format tanggal DD-MM-YYYY pada sel tanggal asli Excel.
    - Nilai numerik standar dengan presisi sesuai masing-masing variabel.
    - Lebar kolom otomatis menyesuaikan panjang header dan isi data.
    """
    work = df[DATASET_COLUMNS].copy()
    headers = [HISTORIS_DISPLAY_HEADERS[c] for c in DATASET_COLUMNS]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data Historis"

    # Gaya header profesional (Navy & teks putih tebal)
    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_align = Alignment(horizontal="center", vertical="center")
    date_align = Alignment(horizontal="center", vertical="center")
    num_align = Alignment(horizontal="right", vertical="center")

    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align
    ws.row_dimensions[1].height = 24

    # Track panjang maksimum karakter tiap kolom untuk auto-fit
    max_lengths = [len(h) for h in headers]

    has_kurs_decimal = bool(((work["Kurs"].astype(float) % 1).abs() > 1e-9).any()) if not work.empty else False
    kurs_num_fmt = "#,##0.00" if has_kurs_decimal else "#,##0"

    for row_idx, (_, r) in enumerate(work.iterrows(), start=2):
        iso_str = parse_date_to_iso(r["Tanggal"])
        dt_val = datetime.strptime(iso_str, "%Y-%m-%d").date()
        gold_val = int(round(float(r["Gold Price"])))
        brent_val = float(r["DCOILBRENTEU"])
        kurs_val = float(r["Kurs"])
        dff_val = float(r["DFF"])

        c_date = ws.cell(row=row_idx, column=1, value=dt_val)
        c_date.number_format = "DD-MM-YYYY"
        c_date.alignment = date_align

        c_gold = ws.cell(row=row_idx, column=2, value=gold_val)
        c_gold.number_format = "#,##0"
        c_gold.alignment = num_align

        c_brent = ws.cell(row=row_idx, column=3, value=brent_val)
        c_brent.number_format = "0.00"
        c_brent.alignment = num_align

        c_kurs = ws.cell(row=row_idx, column=4, value=kurs_val)
        c_kurs.number_format = kurs_num_fmt
        c_kurs.alignment = num_align

        c_dff = ws.cell(row=row_idx, column=5, value=dff_val)
        c_dff.number_format = "0.0000"
        c_dff.alignment = num_align

        display_samples = [
            dt_val.strftime("%d-%m-%Y"),
            f"{gold_val:,}",
            f"{brent_val:.2f}",
            f"{kurs_val:,.2f}" if has_kurs_decimal else f"{int(round(kurs_val)):,}",
            f"{dff_val:.4f}",
        ]
        for i, sample in enumerate(display_samples):
            if len(sample) > max_lengths[i]:
                max_lengths[i] = len(sample)

    # Atur lebar kolom otomatis + margin agar header & isi selalu terlihat utuh
    for col_idx, max_len in enumerate(max_lengths, start=1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = max(max_len + 4, 14)

    ws.freeze_panes = "A2"

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
