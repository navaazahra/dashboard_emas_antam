"""Lapisan akses database SQLite untuk data historis dan riwayat prediksi."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd

from config import DB_PATH, ORIGINAL_DATASET_PATH


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Membuka koneksi SQLite dengan row_factory dict-like dan selalu menutup koneksi dengan aman."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Inisialisasi skema tabel SQLite dan seed awal dari CSV asli jika masih kosong."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS data_historis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tanggal TEXT NOT NULL UNIQUE,
                gold_price REAL NOT NULL,
                dcoilbrenteu REAL NOT NULL,
                kurs REAL NOT NULL,
                dff REAL NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_data_historis_tanggal ON data_historis (tanggal)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS riwayat_prediksi (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                waktu_prediksi TEXT NOT NULL,
                algoritma TEXT NOT NULL,
                skenario TEXT NOT NULL,
                input_json TEXT NOT NULL,
                hasil_prediksi TEXT NOT NULL,
                probabilitas_up REAL,
                probabilitas_down REAL,
                probabilitas_prediksi REAL,
                catatan TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_riwayat_waktu ON riwayat_prediksi (waktu_prediksi)"
        )
        conn.commit()

        row = conn.execute("SELECT COUNT(*) AS cnt FROM data_historis").fetchone()
        if row["cnt"] == 0 and ORIGINAL_DATASET_PATH.exists():
            seed_from_original_csv(db_path=db_path)


def seed_from_original_csv(db_path: Path = DB_PATH) -> int:
    """Memuat ulang tabel data_historis dari file dataset_gabungan_bersih.csv asli (read-only)."""
    if not ORIGINAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"File dataset asli tidak ditemukan: {ORIGINAL_DATASET_PATH}"
        )

    df = pd.read_csv(ORIGINAL_DATASET_PATH)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"]).dt.strftime("%Y-%m-%d")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    records = [
        (
            str(r["Tanggal"]),
            float(r["Gold Price"]),
            float(r["DCOILBRENTEU"]),
            float(r["Kurs"]),
            float(r["DFF"]),
            now,
            now,
        )
        for _, r in df.iterrows()
    ]

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM data_historis")
        conn.executemany(
            """
            INSERT INTO data_historis
                (tanggal, gold_price, dcoilbrenteu, kurs, dff, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    return len(records)


# =============================================================================
# CRUD DATA HISTORIS
# =============================================================================


def get_all_historis_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Mengambil seluruh data historis terurut kronologis berdasarkan tanggal."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, tanggal, gold_price, dcoilbrenteu, kurs, dff, created_at, updated_at
            FROM data_historis
            ORDER BY tanggal ASC
            """
        ).fetchall()

    if not rows:
        return pd.DataFrame(
            columns=["id", "Tanggal", "Gold Price", "DCOILBRENTEU", "Kurs", "DFF", "created_at", "updated_at"]
        )

    df = pd.DataFrame([dict(r) for r in rows])
    df = df.rename(
        columns={
            "tanggal": "Tanggal",
            "gold_price": "Gold Price",
            "dcoilbrenteu": "DCOILBRENTEU",
            "kurs": "Kurs",
            "dff": "DFF",
        }
    )
    return df


def _build_historis_filter_sql(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search_query: Optional[str] = None,
) -> Tuple[str, List[Any]]:
    """Membangun klausa WHERE dan parameter SQL untuk filter tanggal & pencarian data historis."""
    clauses: List[str] = []
    params: List[Any] = []

    if start_date:
        clauses.append("tanggal >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("tanggal <= ?")
        params.append(end_date)
    if search_query and search_query.strip():
        raw_q = search_query.strip()
        q = f"%{raw_q}%"
        # Dukung pencarian tanggal DD-MM-YYYY (15-08-2026 -> 2026-08-15), MM-YYYY (08-2026 -> 2026-08), & angka Indonesia
        alt_iso = None
        if len(raw_q) == 10 and raw_q[2] == "-" and raw_q[5] == "-":
            parts = raw_q.split("-")
            if all(p.isdigit() for p in parts):
                alt_iso = f"{parts[2]}-{parts[1]}-{parts[0]}"
        elif len(raw_q) == 7 and raw_q[2] == "-":
            parts = raw_q.split("-")
            if all(p.isdigit() for p in parts):
                alt_iso = f"{parts[1]}-{parts[0]}"
        alt_num = raw_q.replace(".", "").replace(",", ".")

        clauses.append(
            "(tanggal LIKE ? OR tanggal LIKE ? OR CAST(gold_price AS TEXT) LIKE ? "
            "OR CAST(gold_price AS TEXT) LIKE ? OR CAST(kurs AS TEXT) LIKE ? "
            "OR CAST(kurs AS TEXT) LIKE ? OR CAST(dcoilbrenteu AS TEXT) LIKE ? "
            "OR CAST(dcoilbrenteu AS TEXT) LIKE ? OR CAST(dff AS TEXT) LIKE ? "
            "OR CAST(dff AS TEXT) LIKE ?)"
        )
        iso_param = f"%{alt_iso}%" if alt_iso else q
        num_param = f"%{alt_num}%"
        params.extend(
            [q, iso_param, q, num_param, q, num_param, q, num_param, q, num_param]
        )

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _rows_to_historis_df(rows: List[sqlite3.Row]) -> pd.DataFrame:
    """Mengonversi hasil query sqlite3.Row menjadi DataFrame data historis standar."""
    if not rows:
        return pd.DataFrame(
            columns=["id", "Tanggal", "Gold Price", "DCOILBRENTEU", "Kurs", "DFF", "updated_at"]
        )
    return pd.DataFrame([dict(r) for r in rows]).rename(
        columns={
            "tanggal": "Tanggal",
            "gold_price": "Gold Price",
            "dcoilbrenteu": "DCOILBRENTEU",
            "kurs": "Kurs",
            "dff": "DFF",
        }
    )


def get_historis_filtered(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search_query: Optional[str] = None,
    sort_desc: bool = True,
    page: int = 1,
    page_size: int = 25,
    db_path: Path = DB_PATH,
) -> Tuple[pd.DataFrame, int]:
    """Mengambil data historis dengan filter tanggal, pencarian, sorting, dan pagination."""
    where_sql, params = _build_historis_filter_sql(start_date, end_date, search_query)
    order_dir = "DESC" if sort_desc else "ASC"
    offset = max(0, (page - 1) * page_size)

    with get_connection(db_path) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM data_historis {where_sql}", params
        ).fetchone()["cnt"]

        rows = conn.execute(
            f"""
            SELECT id, tanggal, gold_price, dcoilbrenteu, kurs, dff, updated_at
            FROM data_historis
            {where_sql}
            ORDER BY tanggal {order_dir}
            LIMIT ? OFFSET ?
            """,
            params + [page_size, offset],
        ).fetchall()

    return _rows_to_historis_df(rows), int(total)


def get_historis_filtered_all(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search_query: Optional[str] = None,
    sort_desc: bool = True,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """
    Mengambil SELURUH data historis yang memenuhi filter tanggal & pencarian aktif
    (tanpa batas pagination) untuk keperluan ekspor terfilter yang konsisten dengan tabel.
    """
    where_sql, params = _build_historis_filter_sql(start_date, end_date, search_query)
    order_dir = "DESC" if sort_desc else "ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, tanggal, gold_price, dcoilbrenteu, kurs, dff, updated_at
            FROM data_historis
            {where_sql}
            ORDER BY tanggal {order_dir}
            """,
            params,
        ).fetchall()

    return _rows_to_historis_df(rows)


def get_historis_by_id(record_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Mengambil satu baris data historis berdasarkan ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM data_historis WHERE id = ?", (record_id,)
        ).fetchone()
    return dict(row) if row else None


def get_historis_by_date(tanggal: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Mengambil satu baris data historis berdasarkan tanggal (YYYY-MM-DD)."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM data_historis WHERE tanggal = ?", (tanggal,)
        ).fetchone()
    return dict(row) if row else None


def insert_historis(
    tanggal: str,
    gold_price: float,
    dcoilbrenteu: float,
    kurs: float,
    dff: float,
    db_path: Path = DB_PATH,
) -> int:
    """Menambahkan satu baris data historis baru."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO data_historis
                (tanggal, gold_price, dcoilbrenteu, kurs, dff, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (tanggal, float(gold_price), float(dcoilbrenteu), float(kurs), float(dff), now, now),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_historis(
    record_id: int,
    tanggal: str,
    gold_price: float,
    dcoilbrenteu: float,
    kurs: float,
    dff: float,
    db_path: Path = DB_PATH,
) -> bool:
    """Memperbarui satu baris data historis berdasarkan ID."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE data_historis
            SET tanggal = ?, gold_price = ?, dcoilbrenteu = ?, kurs = ?, dff = ?, updated_at = ?
            WHERE id = ?
            """,
            (tanggal, float(gold_price), float(dcoilbrenteu), float(kurs), float(dff), now, record_id),
        )
        conn.commit()
        return cur.rowcount > 0


def delete_historis(record_id: int, db_path: Path = DB_PATH) -> bool:
    """Menghapus satu baris data historis berdasarkan ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM data_historis WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0


def save_uploaded_dataset(
    df: pd.DataFrame,
    mode: str = "replace",
    db_path: Path = DB_PATH,
) -> Dict[str, int]:
    """
    Menyimpan dataset bersih hasil upload ke SQLite.
    mode:
      - 'replace': mengganti seluruh isi tabel data_historis.
      - 'upsert' : menambah tanggal baru dan memperbarui tanggal yang sudah ada.
    """
    clean = df.copy()
    clean["Tanggal"] = pd.to_datetime(clean["Tanggal"]).dt.strftime("%Y-%m-%d")
    clean = clean.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    records = [
        (
            str(r["Tanggal"]),
            float(r["Gold Price"]),
            float(r["DCOILBRENTEU"]),
            float(r["Kurs"]),
            float(r["DFF"]),
            now,
            now,
        )
        for _, r in clean.iterrows()
    ]

    with get_connection(db_path) as conn:
        if mode == "replace":
            conn.execute("DELETE FROM data_historis")
            conn.executemany(
                """
                INSERT INTO data_historis
                    (tanggal, gold_price, dcoilbrenteu, kurs, dff, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            conn.commit()
            return {"inserted": len(records), "updated": 0, "total": len(records)}

        # mode == 'upsert'
        existing_dates = {
            row["tanggal"]
            for row in conn.execute("SELECT tanggal FROM data_historis").fetchall()
        }
        inserted = 0
        updated = 0
        for rec in records:
            if rec[0] in existing_dates:
                conn.execute(
                    """
                    UPDATE data_historis
                    SET gold_price = ?, dcoilbrenteu = ?, kurs = ?, dff = ?, updated_at = ?
                    WHERE tanggal = ?
                    """,
                    (rec[1], rec[2], rec[3], rec[4], now, rec[0]),
                )
                updated += 1
            else:
                conn.execute(
                    """
                    INSERT INTO data_historis
                        (tanggal, gold_price, dcoilbrenteu, kurs, dff, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rec,
                )
                inserted += 1
        conn.commit()
        total = conn.execute("SELECT COUNT(*) AS cnt FROM data_historis").fetchone()["cnt"]
        return {"inserted": inserted, "updated": updated, "total": int(total)}


# =============================================================================
# CRUD RIWAYAT PREDIKSI
# =============================================================================


def insert_prediksi(
    algoritma: str,
    skenario: str,
    input_values: Dict[str, float],
    hasil_prediksi: str,
    probabilitas_up: Optional[float] = None,
    probabilitas_down: Optional[float] = None,
    probabilitas_prediksi: Optional[float] = None,
    catatan: str = "",
    db_path: Path = DB_PATH,
) -> int:
    """Menyimpan satu catatan riwayat prediksi ke SQLite."""
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    input_json = json.dumps(input_values, ensure_ascii=False)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO riwayat_prediksi (
                waktu_prediksi, algoritma, skenario, input_json,
                hasil_prediksi, probabilitas_up, probabilitas_down,
                probabilitas_prediksi, catatan
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                waktu,
                algoritma,
                skenario,
                input_json,
                hasil_prediksi,
                probabilitas_up,
                probabilitas_down,
                probabilitas_prediksi,
                catatan,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_riwayat_prediksi(
    algoritma: Optional[str] = None,
    skenario: Optional[str] = None,
    hasil: Optional[str] = None,
    search_query: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Mengambil daftar riwayat prediksi dengan dukungan filter dan pencarian."""
    clauses: List[str] = []
    params: List[Any] = []

    if algoritma and algoritma != "Semua":
        clauses.append("algoritma = ?")
        params.append(algoritma)
    if skenario and skenario != "Semua":
        clauses.append("skenario = ?")
        params.append(skenario)
    if hasil and hasil != "Semua":
        clauses.append("hasil_prediksi = ?")
        params.append(hasil)
    if search_query and search_query.strip():
        raw_q = search_query.strip()
        q = f"%{raw_q}%"
        alt_iso = None
        if len(raw_q) == 10 and raw_q[2] == "-" and raw_q[5] == "-":
            parts = raw_q.split("-")
            if all(p.isdigit() for p in parts):
                alt_iso = f"{parts[2]}-{parts[1]}-{parts[0]}"
        iso_param = f"%{alt_iso}%" if alt_iso else q
        clauses.append(
            "(CAST(id AS TEXT) LIKE ? OR waktu_prediksi LIKE ? OR waktu_prediksi LIKE ? "
            "OR algoritma LIKE ? OR skenario LIKE ? OR input_json LIKE ? OR hasil_prediksi LIKE ?)"
        )
        params.extend([q, q, iso_param, q, q, q, q])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, waktu_prediksi, algoritma, skenario, input_json,
                   hasil_prediksi, probabilitas_up, probabilitas_down,
                   probabilitas_prediksi, catatan
            FROM riwayat_prediksi
            {where_sql}
            ORDER BY id DESC
            """,
            params,
        ).fetchall()

    if not rows:
        return pd.DataFrame(
            columns=[
                "id",
                "waktu_prediksi",
                "algoritma",
                "skenario",
                "input_json",
                "hasil_prediksi",
                "probabilitas_up",
                "probabilitas_down",
                "probabilitas_prediksi",
                "catatan",
            ]
        )

    return pd.DataFrame([dict(r) for r in rows])


def delete_riwayat_prediksi(record_id: int, db_path: Path = DB_PATH) -> bool:
    """Menghapus satu baris riwayat prediksi berdasarkan ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM riwayat_prediksi WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0


def delete_all_riwayat_prediksi(db_path: Path = DB_PATH) -> int:
    """Menghapus seluruh riwayat prediksi."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM riwayat_prediksi")
        conn.commit()
        return int(cur.rowcount)
