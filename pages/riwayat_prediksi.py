"""Halaman 6: Riwayat Prediksi (SQLite dengan pencarian, filter, ekspor, dan hapus dengan konfirmasi)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import ALGORITHMS, SCENARIOS
from database.db import (
    delete_all_riwayat_prediksi,
    delete_riwayat_prediksi,
    get_riwayat_prediksi,
)
from utils.formatting import (
    format_brent,
    format_datetime_id,
    format_dff,
    format_gold_price,
    format_int_id,
    format_kurs,
    format_percent_id,
)
from utils.ui_helpers import render_kpi_card, render_page_header


def _format_input_json(raw_json: str) -> str:
    """Mengubah JSON input menjadi string ringkas berformat angka lokal Indonesia."""
    try:
        data = json.loads(raw_json)
        parts = []
        for k, v in data.items():
            if k == "Gold Price":
                parts.append(f"Gold Price: {format_gold_price(v, with_prefix=True)}")
            elif k == "Kurs":
                parts.append(f"Kurs: {format_kurs(v, with_prefix=True)}")
            elif k == "DCOILBRENTEU":
                parts.append(f"Brent: {format_brent(v)}")
            elif k == "DFF":
                parts.append(f"DFF: {format_dff(v, with_suffix=True)}")
            else:
                parts.append(f"{k}: {v}")
        return " | ".join(parts)
    except Exception:
        return str(raw_json)


def render() -> None:
    render_page_header(
        kicker="Log Inferensi",
        title="Riwayat Prediksi",
        description=(
            "Daftar seluruh prediksi yang pernah dijalankan pada aplikasi dan tersimpan di database SQLite. "
            "Dilengkapi fitur pencarian, filter, ekspor CSV, dan penghapusan dengan konfirmasi."
        ),
    )

    all_history = get_riwayat_prediksi()
    total_all = len(all_history)
    up_total = int((all_history["hasil_prediksi"] == "Up").sum()) if total_all > 0 else 0
    down_total = int((all_history["hasil_prediksi"] == "Down").sum()) if total_all > 0 else 0

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_kpi_card("Total Riwayat Prediksi", format_int_id(total_all), "Tersimpan pada SQLite", accent="navy")
    with k2:
        render_kpi_card("Prediksi Up", format_int_id(up_total), "Estimasi harga naik", accent="up")
    with k3:
        render_kpi_card("Prediksi Down", format_int_id(down_total), "Estimasi harga turun", accent="down")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Baris Pencarian & Filter
    f1, f2, f3, f4 = st.columns([1.6, 1, 1.3, 0.9], gap="small")
    with f1:
        search_q = st.text_input(
            "Pencarian",
            placeholder="Cari ID, tanggal (DD-MM-YYYY), nilai input, algoritma...",
            key="riw_search",
        )
    with f2:
        algo_filter = st.selectbox(
            "Algoritma",
            options=["Semua"] + list(ALGORITHMS.keys()),
            key="riw_algo",
        )
    with f3:
        scenario_labels = [v["label"] for v in SCENARIOS.values()]
        scen_filter = st.selectbox(
            "Skenario",
            options=["Semua"] + scenario_labels,
            key="riw_scen",
        )
    with f4:
        hasil_filter = st.selectbox(
            "Hasil",
            options=["Semua", "Up", "Down"],
            key="riw_hasil",
        )

    filtered_df = get_riwayat_prediksi(
        algoritma=algo_filter,
        skenario=scen_filter,
        hasil=hasil_filter,
        search_query=search_q,
    )

    info_c, dl_c = st.columns([3, 1])
    with info_c:
        st.caption(
            f"Menampilkan **{format_int_id(len(filtered_df))}** dari **{format_int_id(total_all)}** riwayat prediksi."
        )
    with dl_c:
        if not filtered_df.empty:
            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh Riwayat (.csv)",
                data=csv_data,
                file_name="riwayat_prediksi_emas_antam.csv",
                mime="text/csv",
                width="stretch",
            )

    if filtered_df.empty:
        st.info(
            "Belum ada riwayat prediksi yang cocok. Jalankan prediksi pada menu **Prediksi** untuk mulai mencatat riwayat."
        )
        return

    display_df = pd.DataFrame(
        {
            "ID": filtered_df["id"],
            "Waktu Prediksi": filtered_df["waktu_prediksi"].apply(format_datetime_id),
            "Algoritma": filtered_df["algoritma"],
            "Skenario": filtered_df["skenario"],
            "Nilai Input": filtered_df["input_json"].apply(_format_input_json),
            "Hasil Prediksi": filtered_df["hasil_prediksi"],
            "Prob. Kelas Terpilih": filtered_df["probabilitas_prediksi"].apply(
                lambda x: format_percent_id(x * 100, decimals=2) if pd.notna(x) else "-"
            ),
            "Prob. Up": filtered_df["probabilitas_up"].apply(
                lambda x: format_percent_id(x * 100, decimals=2) if pd.notna(x) else "-"
            ),
            "Prob. Down": filtered_df["probabilitas_down"].apply(
                lambda x: format_percent_id(x * 100, decimals=2) if pd.notna(x) else "-"
            ),
            "Catatan": filtered_df["catatan"].fillna(""),
        }
    )

    st.dataframe(display_df, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("#### Hapus Riwayat Prediksi")

    col_del_one, col_del_all = st.columns(2, gap="large")
    with col_del_one:
        st.markdown("**Hapus Satu Riwayat**")
        id_options = {
            f"ID #{int(r['id'])} | {format_datetime_id(r['waktu_prediksi'])} | {r['algoritma']} | {r['hasil_prediksi']}": int(r["id"])
            for _, r in filtered_df.iterrows()
        }
        chosen_label = st.selectbox(
            "Pilih riwayat yang akan dihapus:",
            options=list(id_options.keys()),
            key="riw_del_select",
        )
        chosen_id = id_options[chosen_label]
        confirm_one = st.checkbox(
            f"Saya mengonfirmasi penghapusan riwayat ID #{chosen_id}.",
            key=f"riw_confirm_one_{chosen_id}",
        )
        if st.button(
            "Hapus Riwayat Terpilih",
            disabled=not confirm_one,
            width="stretch",
            key=f"riw_btn_del_one_{chosen_id}",
        ):
            if delete_riwayat_prediksi(chosen_id):
                st.success(f"Riwayat prediksi ID #{chosen_id} berhasil dihapus.")
                st.rerun()
            else:
                st.error("Gagal menghapus riwayat prediksi.")

    with col_del_all:
        st.markdown("**Hapus Seluruh Riwayat**")
        st.warning(
            f"Tindakan ini akan menghapus seluruh **{format_int_id(total_all)}** catatan riwayat prediksi dari SQLite secara permanen."
        )
        confirm_all = st.checkbox(
            "Saya mengonfirmasi penghapusan seluruh riwayat prediksi.",
            key="riw_confirm_all",
        )
        if st.button(
            "Hapus Semua Riwayat",
            disabled=not confirm_all,
            width="stretch",
            key="riw_btn_del_all",
        ):
            deleted_cnt = delete_all_riwayat_prediksi()
            st.success(f"Sebanyak {format_int_id(deleted_cnt)} catatan riwayat prediksi telah dihapus.")
            st.rerun()
