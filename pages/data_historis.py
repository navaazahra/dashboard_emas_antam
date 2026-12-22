"""Halaman 2: Pengelolaan Data Historis (CRUD SQLite + Upload Dataset Gabungan & Mentah)."""

from __future__ import annotations

import math
from datetime import date, datetime

import pandas as pd
import streamlit as st

from config import FEATURE_METADATA, HISTORIS_DISPLAY_HEADERS
from database.db import (
    delete_historis,
    get_all_historis_df,
    get_historis_by_date,
    get_historis_by_id,
    get_historis_filtered,
    get_historis_filtered_all,
    insert_historis,
    save_uploaded_dataset,
    seed_from_original_csv,
    update_historis,
)
from utils.formatting import (
    DATE_INPUT_FORMAT,
    export_historis_to_csv_bytes,
    export_historis_to_excel_bytes,
    format_brent,
    format_date_id,
    format_dff,
    format_gold_price,
    format_historis_df_for_display,
    format_int_id,
    format_kurs,
)
from utils.preprocessing import preprocess_and_merge_raw_files
from utils.ui_helpers import render_kpi_card, render_page_header
from utils.validation import (
    get_historical_reference_ranges,
    get_out_of_training_range_warnings,
    read_uploaded_tabular_file,
    validate_combined_dataset,
    validate_single_record,
)


def _format_reference_bounds_caption() -> str:
    """Menyusun ringkasan rentang historis dataset pelatihan sebagai panduan input pengguna."""
    ref = get_historical_reference_ranges()
    return (
        f"Acuan rentang historis dataset pelatihan — "
        f"Gold Price: **{format_gold_price(ref['Gold Price'][0])}–{format_gold_price(ref['Gold Price'][1])}** Rp/gram | "
        f"Brent: **{format_brent(ref['DCOILBRENTEU'][0])}–{format_brent(ref['DCOILBRENTEU'][1])}** USD/barel | "
        f"Kurs: **{format_kurs(ref['Kurs'][0])}–{format_kurs(ref['Kurs'][1])}** Rp/USD | "
        f"DFF: **{format_dff(ref['DFF'][0], True)}–{format_dff(ref['DFF'][1], True)}** "
        f"(batas wajar DFF: 0,0000%–20,0000%)."
    )


def _render_crud_table_tab() -> None:
    """Tab 1: Read, Search, Filter Tanggal, Pagination, Update, dan Delete data historis."""
    all_df = get_all_historis_df()
    total_all = len(all_df)

    if total_all > 0:
        min_date = pd.to_datetime(all_df["Tanggal"]).min().date()
        max_date = pd.to_datetime(all_df["Tanggal"]).max().date()
    else:
        min_date = date(2020, 1, 1)
        max_date = date.today()

    # Baris filter & pencarian
    f1, f2, f3, f4, f5 = st.columns([1.8, 1.1, 1.1, 1.0, 0.9], gap="small")
    with f1:
        search_q = st.text_input(
            "Pencarian",
            placeholder="Cari tanggal (DD-MM-YYYY) atau angka...",
            key="hist_search_q",
        )
    with f2:
        start_d = st.date_input(
            "Dari Tanggal (DD-MM-YYYY)",
            value=min_date,
            min_value=date(2000, 1, 1),
            max_value=date(2100, 12, 31),
            format=DATE_INPUT_FORMAT,
            key="hist_start_date",
        )
    with f3:
        end_d = st.date_input(
            "Sampai Tanggal (DD-MM-YYYY)",
            value=max_date,
            min_value=date(2000, 1, 1),
            max_value=date(2100, 12, 31),
            format=DATE_INPUT_FORMAT,
            key="hist_end_date",
        )
    with f4:
        sort_opt = st.selectbox(
            "Urutan Tanggal",
            options=["Terbaru ke Terlama", "Terlama ke Terbaru"],
            key="hist_sort",
        )
    with f5:
        page_size = st.selectbox(
            "Baris / Halaman",
            options=[15, 25, 50, 100],
            index=1,
            key="hist_page_size",
        )

    if start_d > end_d:
        st.warning("Tanggal awal tidak boleh melebihi tanggal akhir.")
        return

    sort_desc = sort_opt == "Terbaru ke Terlama"

    # Reset halaman jika filter berubah
    filter_sig = (search_q, str(start_d), str(end_d), sort_desc, page_size)
    if st.session_state.get("hist_filter_sig") != filter_sig:
        st.session_state["hist_filter_sig"] = filter_sig
        st.session_state["hist_page"] = 1

    current_page = int(st.session_state.get("hist_page", 1))

    # Query tetap menggunakan YYYY-MM-DD internal agar filter & sorting kronologis akurat
    page_df, total_filtered = get_historis_filtered(
        start_date=start_d.strftime("%Y-%m-%d"),
        end_date=end_d.strftime("%Y-%m-%d"),
        search_query=search_q,
        sort_desc=sort_desc,
        page=current_page,
        page_size=page_size,
    )

    total_pages = max(1, math.ceil(total_filtered / page_size))
    if current_page > total_pages:
        current_page = total_pages
        st.session_state["hist_page"] = current_page
        page_df, total_filtered = get_historis_filtered(
            start_date=start_d.strftime("%Y-%m-%d"),
            end_date=end_d.strftime("%Y-%m-%d"),
            search_query=search_q,
            sort_desc=sort_desc,
            page=current_page,
            page_size=page_size,
        )

    # Ambil seluruh baris yang memenuhi filter & pencarian aktif (bukan hanya 1 halaman pagination)
    filtered_export_df = get_historis_filtered_all(
        start_date=start_d.strftime("%Y-%m-%d"),
        end_date=end_d.strftime("%Y-%m-%d"),
        search_query=search_q,
        sort_desc=sort_desc,
    )
    export_count = len(filtered_export_df)
    is_filtered = bool((search_q and search_q.strip()) or start_d > min_date or end_d < max_date)
    file_suffix = "_terfilter" if is_filtered else ""

    # Bar informasi & ekspor CSV / Excel mengikuti filter aktif
    info_col, dl_csv_col, dl_xlsx_col = st.columns([2.2, 1.1, 1.1], gap="small")
    with info_col:
        st.caption(
            f"Menampilkan **{format_int_id(len(page_df))}** dari **{format_int_id(total_filtered)}** data yang cocok "
            f"(Total database: **{format_int_id(total_all)}** baris | Halaman **{format_int_id(current_page)} / {format_int_id(total_pages)}**)."
        )
    with dl_csv_col:
        csv_bytes = export_historis_to_csv_bytes(filtered_export_df) if export_count > 0 else b""
        st.download_button(
            label=f"Unduh CSV ({format_int_id(export_count)} baris)",
            data=csv_bytes,
            file_name=f"data_historis_emas_antam{file_suffix}.csv",
            mime="text/csv",
            disabled=(export_count == 0),
            width="stretch",
        )
    with dl_xlsx_col:
        xlsx_bytes = export_historis_to_excel_bytes(filtered_export_df) if export_count > 0 else b""
        st.download_button(
            label=f"Unduh Excel ({format_int_id(export_count)} baris)",
            data=xlsx_bytes,
            file_name=f"data_historis_emas_antam{file_suffix}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            disabled=(export_count == 0),
            width="stretch",
        )

    if page_df.empty:
        st.info("Tidak ada data historis yang sesuai dengan filter atau pencarian Anda.")
    else:
        display_df = format_historis_df_for_display(page_df, include_id=True)
        h = HISTORIS_DISPLAY_HEADERS
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "ID": st.column_config.NumberColumn("ID", width="small"),
                h["Tanggal"]: st.column_config.TextColumn(h["Tanggal"]),
                h["Gold Price"]: st.column_config.TextColumn(h["Gold Price"]),
                h["DCOILBRENTEU"]: st.column_config.TextColumn(h["DCOILBRENTEU"]),
                h["Kurs"]: st.column_config.TextColumn(h["Kurs"]),
                h["DFF"]: st.column_config.TextColumn(h["DFF"]),
            },
        )

        # Kontrol Pagination
        p1, p2, p3, p4, p5 = st.columns([1, 1, 1.5, 1, 1])
        with p1:
            if st.button("Awal", disabled=(current_page <= 1), width="stretch", key="pg_first"):
                st.session_state["hist_page"] = 1
                st.rerun()
        with p2:
            if st.button("Sebelumnya", disabled=(current_page <= 1), width="stretch", key="pg_prev"):
                st.session_state["hist_page"] = current_page - 1
                st.rerun()
        with p3:
            jump_page = st.number_input(
                "Halaman",
                min_value=1,
                max_value=total_pages,
                value=current_page,
                step=1,
                label_visibility="collapsed",
                key="pg_jump",
            )
            if int(jump_page) != current_page:
                st.session_state["hist_page"] = int(jump_page)
                st.rerun()
        with p4:
            if st.button("Berikutnya", disabled=(current_page >= total_pages), width="stretch", key="pg_next"):
                st.session_state["hist_page"] = current_page + 1
                st.rerun()
        with p5:
            if st.button("Akhir", disabled=(current_page >= total_pages), width="stretch", key="pg_last"):
                st.session_state["hist_page"] = total_pages
                st.rerun()

        st.markdown("---")

        # Bagian Ubah (Update) dan Hapus (Delete)
        st.markdown("#### Ubah atau Hapus Data Terpilih")
        record_options = {
            f"ID #{int(r['id'])} | {format_date_id(r['Tanggal'])} | Emas Rp {format_gold_price(r['Gold Price'])}": int(r["id"])
            for _, r in page_df.iterrows()
        }
        selected_label = st.selectbox(
            "Pilih baris data dari halaman aktif untuk diubah atau dihapus:",
            options=list(record_options.keys()),
            key="crud_select_record",
        )
        selected_id = record_options[selected_label]
        rec = get_historis_by_id(selected_id)

        if rec is not None:
            col_edit, col_del = st.columns([1.45, 1], gap="large")

            with col_edit:
                st.markdown("**Edit Data (Update)**")
                st.caption(
                    "Gunakan format lokal Indonesia: tanggal `DD-MM-YYYY`, ribuan dengan titik (`.`), "
                    "desimal dengan koma (`,`). Contoh: `1.700.000`, `16.000`, `75,32`, `4,3300`. "
                    + _format_reference_bounds_caption()
                )
                for warn_msg in st.session_state.pop("hist_edit_warnings", []):
                    st.warning(warn_msg)
                with st.form(key=f"edit_form_{selected_id}"):
                    ec1, ec2 = st.columns(2)
                    with ec1:
                        edit_tanggal = st.date_input(
                            "Tanggal",
                            value=datetime.strptime(rec["tanggal"], "%Y-%m-%d").date(),
                            format=DATE_INPUT_FORMAT,
                        )
                        edit_gold = st.text_input(
                            HISTORIS_DISPLAY_HEADERS["Gold Price"],
                            value=format_gold_price(rec["gold_price"]),
                            placeholder="Contoh: 1.700.000",
                            help="Angka rupiah tanpa desimal dengan pemisah ribuan titik.",
                        )
                        edit_kurs = st.text_input(
                            HISTORIS_DISPLAY_HEADERS["Kurs"],
                            value=format_kurs(rec["kurs"]),
                            placeholder="Contoh: 16.000",
                            help="Pemisah ribuan titik; tambahkan koma jika ada desimal (contoh: 16.000,50).",
                        )
                    with ec2:
                        edit_brent = st.text_input(
                            HISTORIS_DISPLAY_HEADERS["DCOILBRENTEU"],
                            value=format_brent(rec["dcoilbrenteu"]),
                            placeholder="Contoh: 75,32",
                            help="Gunakan koma untuk desimal (dua angka desimal, contoh: 75,32).",
                        )
                        edit_dff = st.text_input(
                            HISTORIS_DISPLAY_HEADERS["DFF"],
                            value=format_dff(rec["dff"]),
                            placeholder="Contoh: 4,3300",
                            help="Gunakan koma untuk desimal (hingga empat angka desimal, contoh: 4,3300).",
                        )

                    save_edit = st.form_submit_button("Simpan Perubahan", type="primary")
                    if save_edit:
                        ok, errs, cleaned = validate_single_record(
                            edit_tanggal, edit_gold, edit_brent, edit_kurs, edit_dff
                        )
                        if not ok:
                            for e in errs:
                                st.error(e)
                        else:
                            existing = get_historis_by_date(cleaned["Tanggal"])
                            if existing and int(existing["id"]) != selected_id:
                                st.error(
                                    f"Tanggal {format_date_id(cleaned['Tanggal'])} sudah digunakan oleh data lain (ID #{existing['id']})."
                                )
                            else:
                                updated = update_historis(
                                    record_id=selected_id,
                                    tanggal=cleaned["Tanggal"],
                                    gold_price=cleaned["Gold Price"],
                                    dcoilbrenteu=cleaned["DCOILBRENTEU"],
                                    kurs=cleaned["Kurs"],
                                    dff=cleaned["DFF"],
                                )
                                if updated:
                                    range_warnings = get_out_of_training_range_warnings(cleaned)
                                    if range_warnings:
                                        st.session_state["hist_edit_warnings"] = range_warnings
                                    st.success(
                                        f"Data ID #{selected_id} ({format_date_id(cleaned['Tanggal'])}) berhasil diperbarui."
                                    )
                                    st.rerun()
                                else:
                                    st.error("Gagal memperbarui data.")

            with col_del:
                st.markdown("**Hapus Data (Delete)**")
                rec_date_id = format_date_id(rec["tanggal"])
                st.warning(
                    f"Anda akan menghapus data:\n\n"
                    f"- **ID:** #{selected_id}\n"
                    f"- **Tanggal:** {rec_date_id}\n"
                    f"- **Gold Price:** {format_gold_price(rec['gold_price'], with_prefix=True)}\n"
                    f"- **Brent:** {format_brent(rec['dcoilbrenteu'])} | "
                    f"**Kurs:** {format_kurs(rec['kurs'], with_prefix=True)} | "
                    f"**DFF:** {format_dff(rec['dff'], with_suffix=True)}"
                )
                confirm_del = st.checkbox(
                    f"Saya mengonfirmasi penghapusan data ID #{selected_id} ({rec_date_id}).",
                    key=f"confirm_del_{selected_id}",
                )
                if st.button(
                    "Hapus Data Permanen",
                    disabled=not confirm_del,
                    width="stretch",
                    key=f"btn_del_{selected_id}",
                ):
                    if delete_historis(selected_id):
                        st.success(f"Data ID #{selected_id} ({rec_date_id}) berhasil dihapus.")
                        st.rerun()
                    else:
                        st.error("Data gagal dihapus atau sudah tidak ditemukan.")

    # Utilitas pemulihan dataset awal dari CSV asli (tanpa menimpa file asli)
    with st.expander("Pulihkan Database ke Dataset Penelitian Awal (dataset_gabungan_bersih.csv)"):
        st.caption(
            "Fitur ini hanya memuat ulang isi tabel SQLite dari file asli penelitian "
            "(read-only) apabila Anda ingin mengembalikan data setelah uji coba CRUD/upload."
        )
        confirm_reset = st.checkbox(
            "Konfirmasi: ganti seluruh tabel data_historis dengan 2.284 baris dataset asli.",
            key="confirm_reset_seed",
        )
        if st.button("Pulihkan Dataset Awal", disabled=not confirm_reset, key="btn_reset_seed"):
            try:
                cnt = seed_from_original_csv()
                st.success(f"Berhasil memulihkan {format_int_id(cnt)} baris dari dataset asli penelitian.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal memulihkan dataset awal: {exc}")


def _render_create_tab() -> None:
    """Tab 2: Tambah Data Historis Baru (Create) dengan format lokal Indonesia."""
    st.markdown("#### Tambah Observasi Data Historis Baru")
    st.caption(
        "Masukkan tanggal dalam format **DD-MM-YYYY** dan angka dalam format lokal Indonesia "
        "(titik `.` untuk ribuan, koma `,` untuk desimal — contoh: `1.700.000`, `16.000`, `75,32`, `4,3300`). "
        "Nilai akan divalidasi dan disimpan sebagai tipe numerik standar & tanggal ISO di SQLite tanpa melatih ulang model."
    )
    st.caption(_format_reference_bounds_caption())

    with st.form("create_historis_form", clear_on_submit=False):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            new_tanggal = st.date_input(
                "Tanggal",
                value=date.today(),
                format=DATE_INPUT_FORMAT,
            )
            new_gold = st.text_input(
                HISTORIS_DISPLAY_HEADERS["Gold Price"],
                value="1.700.000",
                placeholder="Contoh: 1.700.000",
                help=FEATURE_METADATA["Gold Price"]["help"] + " Gunakan pemisah ribuan titik tanpa desimal.",
            )
            new_kurs = st.text_input(
                HISTORIS_DISPLAY_HEADERS["Kurs"],
                value="16.000",
                placeholder="Contoh: 16.000 atau 16.000,50",
                help=FEATURE_METADATA["Kurs"]["help"] + " Gunakan titik untuk ribuan dan koma untuk desimal bila ada.",
            )
        with c2:
            new_brent = st.text_input(
                HISTORIS_DISPLAY_HEADERS["DCOILBRENTEU"],
                value="75,32",
                placeholder="Contoh: 75,32",
                help=FEATURE_METADATA["DCOILBRENTEU"]["help"] + " Gunakan koma untuk desimal (contoh: 75,32).",
            )
            new_dff = st.text_input(
                HISTORIS_DISPLAY_HEADERS["DFF"],
                value="4,3300",
                placeholder="Contoh: 4,3300",
                help=FEATURE_METADATA["DFF"]["help"] + " Gunakan koma untuk desimal hingga 4 digit (contoh: 4,3300).",
            )

        submitted = st.form_submit_button("Simpan Data Baru", type="primary")
        if submitted:
            ok, errs, cleaned = validate_single_record(
                new_tanggal, new_gold, new_brent, new_kurs, new_dff
            )
            if not ok:
                for e in errs:
                    st.error(e)
            else:
                existing = get_historis_by_date(cleaned["Tanggal"])
                if existing:
                    st.error(
                        f"Data untuk tanggal **{format_date_id(cleaned['Tanggal'])}** sudah ada (ID #{existing['id']}). "
                        "Gunakan tab Daftar Data untuk memperbarui data tersebut."
                    )
                else:
                    try:
                        new_id = insert_historis(
                            tanggal=cleaned["Tanggal"],
                            gold_price=cleaned["Gold Price"],
                            dcoilbrenteu=cleaned["DCOILBRENTEU"],
                            kurs=cleaned["Kurs"],
                            dff=cleaned["DFF"],
                        )
                        st.success(
                            f"Data baru untuk tanggal **{format_date_id(cleaned['Tanggal'])}** berhasil disimpan "
                            f"(ID #{new_id} | Gold Price: {format_gold_price(cleaned['Gold Price'], with_prefix=True)}, "
                            f"Brent: {format_brent(cleaned['DCOILBRENTEU'])}, "
                            f"Kurs: {format_kurs(cleaned['Kurs'], with_prefix=True)}, "
                            f"DFF: {format_dff(cleaned['DFF'], with_suffix=True)})."
                        )
                        for warn_msg in get_out_of_training_range_warnings(cleaned):
                            st.warning(warn_msg)
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat menyimpan ke database: {exc}")


def _render_upload_combined_tab() -> None:
    """Tab 3: Upload Dataset Gabungan (CSV / Excel) dengan validasi & preview."""
    st.markdown("#### A. Upload Dataset Gabungan (CSV atau Excel)")
    st.caption(
        "Struktur kolom wajib: `Tanggal`, `Gold Price`, `DCOILBRENTEU`, `Kurs`, `DFF`. "
        "Data akan divalidasi dan ditampilkan preview-nya sebelum Anda menyetujui penyimpanan ke SQLite."
    )

    uploaded = st.file_uploader(
        "Pilih file dataset gabungan (.csv / .xlsx)",
        type=["csv", "xlsx", "xls"],
        key="upload_combined_file",
    )

    opt1, opt2 = st.columns(2)
    with opt1:
        auto_drop_missing = st.checkbox(
            "Otomatis buang baris dengan nilai kosong / format tidak valid",
            value=True,
            key="comb_drop_missing",
        )
    with opt2:
        auto_dedup = st.checkbox(
            "Otomatis hapus duplikasi tanggal (pertahankan baris terakhir)",
            value=True,
            key="comb_dedup",
        )

    if uploaded is None:
        return

    try:
        raw_df = read_uploaded_tabular_file(uploaded)
    except Exception as exc:
        st.error(f"Gagal membaca file: {exc}")
        return

    is_valid, errors, report, clean_df = validate_combined_dataset(
        raw_df,
        drop_missing=auto_drop_missing,
        deduplicate_dates=auto_dedup,
    )

    # Laporan Validasi
    st.markdown("##### Laporan Pemeriksaan & Validasi Dataset")
    date_range_str = (
        f"{format_date_id(report['date_min'])} s.d. {format_date_id(report['date_max'])}"
        if report["date_min"]
        else "-"
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Baris Awal", format_int_id(report["initial_rows"]), "Total baris dalam file")
    with m2:
        render_kpi_card(
            "Missing / Invalid",
            format_int_id(report["total_missing_rows"]),
            f"Tanggal invalid: {format_int_id(report['invalid_date_rows'])}",
            accent="down" if report["total_missing_rows"] > 0 else "up",
        )
    with m3:
        render_kpi_card(
            "Duplikasi Tanggal",
            format_int_id(report["duplicate_date_rows"]),
            "Tanggal ganda terdeteksi",
            accent="gold" if report["duplicate_date_rows"] > 0 else "up",
        )
    with m4:
        render_kpi_card(
            "Baris Valid Siap Simpan",
            format_int_id(report["final_rows"]),
            date_range_str,
            accent="navy",
        )

    if report["missing_value_counts"]:
        with st.expander("Detail Missing Value per Kolom"):
            miss_df = pd.DataFrame(
                [
                    {"Kolom": k, "Jumlah Kosong / Invalid": format_int_id(v)}
                    for k, v in report["missing_value_counts"].items()
                ]
            )
            st.dataframe(miss_df, width="stretch", hide_index=True)

    if not is_valid or clean_df is None:
        for err in errors:
            st.error(err)
        return

    st.success("Validasi berhasil. Periksa preview data di bawah ini sebelum menyimpan ke SQLite.")

    st.markdown("##### Preview Dataset (10 Baris Pertama & 5 Baris Terakhir)")
    preview_raw = (
        pd.concat([clean_df.head(10), clean_df.tail(5)]).drop_duplicates()
        if len(clean_df) > 15
        else clean_df
    )
    st.dataframe(
        format_historis_df_for_display(preview_raw, include_id=False),
        width="stretch",
        hide_index=True,
    )

    save_mode = st.radio(
        "Mode Penyimpanan ke SQLite:",
        options=["upsert", "replace"],
        format_func=lambda x: (
            "Tambah / Perbarui Berdasarkan Tanggal (Upsert — mempertahankan tanggal lain)"
            if x == "upsert"
            else "Ganti Seluruh Data Historis di Database (Replace)"
        ),
        horizontal=False,
        key="comb_save_mode",
    )

    confirm_comb_replace = True
    if save_mode == "replace":
        st.warning(
            "Mode **Replace** akan menghapus dan mengganti seluruh data historis di database SQLite "
            "dengan dataset gabungan yang diunggah."
        )
        confirm_comb_replace = st.checkbox(
            "Saya mengonfirmasi penggantian seluruh data historis di SQLite.",
            key="confirm_comb_replace",
        )

    if st.button(
        "Setujui & Simpan Dataset Gabungan ke SQLite",
        type="primary",
        disabled=(save_mode == "replace" and not confirm_comb_replace),
        key="btn_save_combined",
    ):
        try:
            res = save_uploaded_dataset(clean_df, mode=save_mode)
            st.success(
                f"Dataset berhasil disimpan ke SQLite! Ditambahkan: {format_int_id(res['inserted'])}, "
                f"Diperbarui: {format_int_id(res['updated'])}, Total data di database: {format_int_id(res['total'])} baris."
            )
        except Exception as exc:
            st.error(f"Gagal menyimpan dataset ke SQLite: {exc}")


def _render_upload_raw_tab() -> None:
    """Tab 4: Upload 4 File Dataset Mentah + Backward As-Of Wajib & Permanen + Laporan."""
    st.markdown("#### B. Upload Dataset Mentah (4 Sumber Data Penelitian)")
    st.caption(
        "Unggah empat file mentah (CSV atau Excel). Sistem akan membersihkan masing-masing file "
        "dan menggabungkannya secara otomatis mengikuti prosedur penelitian."
    )

    # Metode penyelarasan waktu dikunci secara permanen sesuai metodologi penelitian
    st.info(
        "**Metode Penyelarasan Waktu (Dikunci Permanen Sesuai Metodologi Penelitian):** "
        "Backward As-Of (`direction='backward'`, `allow_exact_matches=False`). "
        "Metode ini bersifat wajib dan tidak dapat dinonaktifkan. Setiap nilai variabel makroekonomi "
        "(Brent, JISDOR, dan DFF) selalu diambil dari tanggal **sebelum** tanggal observasi harga emas ANTAM "
        "(bukan tanggal yang sama atau setelahnya) untuk mencegah kebocoran informasi (*look-ahead bias*)."
    )

    u1, u2 = st.columns(2, gap="medium")
    with u1:
        f_antam = st.file_uploader(
            "1. File Data Harga Emas ANTAM (.csv / .xlsx)",
            type=["csv", "xlsx", "xls"],
            key="raw_antam",
        )
        f_jisdor = st.file_uploader(
            "3. File Data Kurs USD/IDR JISDOR (.csv / .xlsx)",
            type=["csv", "xlsx", "xls"],
            key="raw_jisdor",
        )
    with u2:
        f_brent = st.file_uploader(
            "2. File Data Minyak Mentah Brent (.csv / .xlsx)",
            type=["csv", "xlsx", "xls"],
            key="raw_brent",
        )
        f_dff = st.file_uploader(
            "4. File Data Federal Funds Rate / DFF (.csv / .xlsx)",
            type=["csv", "xlsx", "xls"],
            key="raw_dff",
        )

    st.markdown("##### Filter Rentang Tanggal (Opsional)")
    use_date_filter = st.checkbox(
        "Aktifkan filter rentang tanggal (jika tidak diaktifkan, seluruh rentang data yang tersedia akan diproses)",
        value=False,
        key="raw_use_date_filter",
        help="Filter ini hanya membatasi rentang tanggal observasi ANTAM dan tidak mengubah metode Backward As-Of.",
    )

    start_filter = None
    end_filter = None
    if use_date_filter:
        d1, d2 = st.columns(2)
        with d1:
            start_d_raw = st.date_input(
                "Tanggal Awal (DD-MM-YYYY)",
                value=date(2020, 1, 1),
                format=DATE_INPUT_FORMAT,
                key="raw_start_d",
            )
        with d2:
            end_d_raw = st.date_input(
                "Tanggal Akhir (DD-MM-YYYY)",
                value=date.today(),
                format=DATE_INPUT_FORMAT,
                key="raw_end_d",
            )
        if start_d_raw > end_d_raw:
            st.warning("Tanggal awal tidak boleh melebihi tanggal akhir.")
            return
        start_filter = start_d_raw.strftime("%Y-%m-%d")
        end_filter = end_d_raw.strftime("%Y-%m-%d")

    all_ready = all(f is not None for f in [f_antam, f_brent, f_jisdor, f_dff])

    if st.button(
        "Jalankan Preprocessing & Gabungkan 4 File",
        type="primary",
        disabled=not all_ready,
        key="btn_run_raw_preprocess",
    ):
        try:
            merged_df, report = preprocess_and_merge_raw_files(
                antam_file=f_antam,
                brent_file=f_brent,
                jisdor_file=f_jisdor,
                dff_file=f_dff,
                start_date_filter=start_filter,
                end_date_filter=end_filter,
            )
            st.session_state["raw_merged_df"] = merged_df
            st.session_state["raw_merged_report"] = report
            st.success("Preprocessing dan penggabungan selesai! Silakan tinjau laporan di bawah ini sebelum menyimpan.")
        except Exception as exc:
            st.session_state.pop("raw_merged_df", None)
            st.session_state.pop("raw_merged_report", None)
            st.error(f"Gagal memproses file mentah: {exc}")

    if not all_ready:
        st.info("Unggah keempat file (ANTAM, Brent, JISDOR, dan DFF) untuk menjalankan preprocessing.")

    # Tampilkan laporan & preview jika sudah diproses
    if "raw_merged_df" in st.session_state and "raw_merged_report" in st.session_state:
        merged_df: pd.DataFrame = st.session_state["raw_merged_df"]
        report = st.session_state["raw_merged_report"]

        st.markdown("---")
        st.markdown("##### Laporan Preprocessing & Penyelarasan Waktu")
        st.info(f"**Metode Penyelarasan:** {report['alignment_method']}")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Basis ANTAM", format_int_id(report["antam_rows_before_merge"]), "Sebelum penggabungan")
        with k2:
            render_kpi_card(
                "Baris Dibuang (NA)",
                format_int_id(report["rows_dropped_after_merge"]),
                "Belum ada data makro sebelumnya",
                accent="slate",
            )
        with k3:
            render_kpi_card(
                "Dataset Final",
                format_int_id(report["final_rows"]),
                f"{format_date_id(report['date_min'])} s.d. {format_date_id(report['date_max'])}",
                accent="navy",
            )
        with k4:
            render_kpi_card(
                "Distribusi Target",
                f"{format_int_id(report['binary_count'])} biner",
                f"Up: {format_int_id(report['up_count'])} | Down: {format_int_id(report['down_count'])} | Flat: {format_int_id(report['flat_count'])}",
                accent="gold",
            )

        st.markdown("###### Ringkasan Pembersihan per Sumber Data")
        src_rows = []
        for s in report["sources"]:
            src_rows.append(
                {
                    "Sumber Data": s["source"],
                    "Kolom Tanggal": s["detected_date_col"],
                    "Kolom Nilai": s["detected_value_col"],
                    "Baris Awal": format_int_id(s["initial_rows"]),
                    "Tanggal Invalid": format_int_id(s["invalid_dates"]),
                    "Missing Value": format_int_id(s["missing_values"]),
                    "Nilai Tidak Wajar": format_int_id(s["invalid_numeric"]),
                    "Duplikat Dihapus": format_int_id(s["duplicate_dates_removed"]),
                    "Baris Bersih": format_int_id(s["clean_rows"]),
                    "Tanggal Awal": format_date_id(s["date_min"]),
                    "Tanggal Akhir": format_date_id(s["date_max"]),
                }
            )
        st.dataframe(pd.DataFrame(src_rows), width="stretch", hide_index=True)

        st.markdown("###### Preview Hasil Penggabungan (10 Baris Pertama & 5 Baris Terakhir)")
        prev_raw = (
            pd.concat([merged_df.head(10), merged_df.tail(5)]).drop_duplicates()
            if len(merged_df) > 15
            else merged_df
        )
        st.dataframe(
            format_historis_df_for_display(prev_raw, include_id=False),
            width="stretch",
            hide_index=True,
        )

        raw_save_mode = st.radio(
            "Mode Penyimpanan Hasil Preprocessing ke SQLite:",
            options=["replace", "upsert"],
            format_func=lambda x: (
                "Ganti Seluruh Data Historis di Database (Replace)"
                if x == "replace"
                else "Tambah / Perbarui Berdasarkan Tanggal (Upsert)"
            ),
            key="raw_save_mode",
        )

        confirm_raw_replace = True
        if raw_save_mode == "replace":
            st.warning(
                "Mode **Replace** akan menghapus dan mengganti seluruh data historis di database SQLite "
                "dengan hasil preprocessing ini."
            )
            confirm_raw_replace = st.checkbox(
                "Saya mengonfirmasi penggantian seluruh data historis di SQLite.",
                key="confirm_raw_replace",
            )

        col_save, col_clear = st.columns([2, 1])
        with col_save:
            if st.button(
                "Setujui Laporan & Simpan Hasil ke SQLite",
                type="primary",
                disabled=(raw_save_mode == "replace" and not confirm_raw_replace),
                width="stretch",
                key="btn_approve_raw_save",
            ):
                try:
                    res = save_uploaded_dataset(merged_df, mode=raw_save_mode)
                    st.success(
                        f"Hasil preprocessing berhasil disimpan ke SQLite! Ditambahkan: {format_int_id(res['inserted'])}, "
                        f"Diperbarui: {format_int_id(res['updated'])}, Total data saat ini: {format_int_id(res['total'])} baris."
                    )
                    st.session_state.pop("raw_merged_df", None)
                    st.session_state.pop("raw_merged_report", None)
                except Exception as exc:
                    st.error(f"Gagal menyimpan hasil preprocessing: {exc}")
        with col_clear:
            if st.button("Batalkan Preview", width="stretch", key="btn_cancel_raw"):
                st.session_state.pop("raw_merged_df", None)
                st.session_state.pop("raw_merged_report", None)
                st.rerun()


def render() -> None:
    render_page_header(
        kicker="Manajemen Basis Data",
        title="Data Historis & Preprocessing",
        description=(
            "Kelola data historis harga emas ANTAM dan variabel makroekonomi pada database SQLite "
            "(Create, Read, Update, Delete, pencarian, filter tanggal, pagination, serta unggah dataset gabungan maupun mentah)."
        ),
    )

    tab_list, tab_create, tab_combined, tab_raw = st.tabs(
        [
            "Daftar Data & Edit/Hapus",
            "Tambah Data Baru",
            "Upload Dataset Gabungan",
            "Upload Dataset Mentah (4 File)",
        ]
    )

    with tab_list:
        _render_crud_table_tab()
    with tab_create:
        _render_create_tab()
    with tab_combined:
        _render_upload_combined_tab()
    with tab_raw:
        _render_upload_raw_tab()
