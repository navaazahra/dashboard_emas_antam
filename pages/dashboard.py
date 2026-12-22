"""Halaman 1: Dashboard Ringkasan Penelitian, Data Historis, dan Performa Model."""

from __future__ import annotations

import streamlit as st

from config import EXPERIMENT_EXCEL_PATH, RESEARCH_TITLE
from database.db import get_all_historis_df
from utils.formatting import (
    format_date_id,
    format_gold_price,
    format_int_id,
    format_metric_id,
    format_percent_id,
)
from utils.model_loader import (
    load_baseline_results,
    load_evaluation_results,
    load_metadata,
)
from utils.preprocessing import compute_dataset_summary
from utils.ui_helpers import render_kpi_card, render_page_header
from utils.visualization import (
    plot_all_metrics_overview,
    plot_gold_price_trend,
    plot_target_distribution,
)


def render() -> None:
    render_page_header(
        kicker="Ringkasan Penelitian",
        title="Dashboard Analisis Harga Emas ANTAM",
        description=RESEARCH_TITLE,
    )

    df = get_all_historis_df()
    summary = compute_dataset_summary(df)
    date_range_id = f"{format_date_id(summary['date_min'])} s.d. {format_date_id(summary['date_max'])}"

    # KPI Row 1: Ringkasan Data & Distribusi Target
    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    with c1:
        render_kpi_card(
            label="Total Data Historis",
            value=format_int_id(summary["total_rows"]),
            subtitle=date_range_id,
            accent="navy",
        )
    with c2:
        render_kpi_card(
            label="Dataset Pemodelan Biner",
            value=format_int_id(summary["binary_count"]),
            subtitle="Observasi Up + Down (tanpa Flat)",
            accent="gold",
        )
    with c3:
        up_pct = (
            summary["up_count"] / summary["binary_count"] * 100
            if summary["binary_count"] > 0
            else 0.0
        )
        render_kpi_card(
            label="Kelas Up (Naik)",
            value=format_int_id(summary["up_count"]),
            subtitle=f"{format_percent_id(up_pct, decimals=1)} dari dataset biner",
            accent="up",
        )
    with c4:
        down_pct = (
            summary["down_count"] / summary["binary_count"] * 100
            if summary["binary_count"] > 0
            else 0.0
        )
        render_kpi_card(
            label="Kelas Down (Turun)",
            value=format_int_id(summary["down_count"]),
            subtitle=f"{format_percent_id(down_pct, decimals=1)} dari dataset biner",
            accent="down",
        )
    with c5:
        render_kpi_card(
            label="Kelas Flat (Tetap)",
            value=format_int_id(summary["flat_count"]),
            subtitle="Dikeluarkan sesuai rancangan",
            accent="slate",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Ringkasan Metodologi Penelitian
    with st.container():
        split_desc = "Pembagian data kronologis"
        try:
            meta = load_metadata()
            if "jumlah_training" in meta and "jumlah_testing" in meta:
                tr_start = format_date_id(str(meta.get("tanggal_training_awal", ""))[:10])
                tr_end = format_date_id(str(meta.get("tanggal_training_akhir", ""))[:10])
                te_start = format_date_id(str(meta.get("tanggal_testing_awal", ""))[:10])
                te_end = format_date_id(str(meta.get("tanggal_testing_akhir", ""))[:10])
                split_desc = (
                    f"Latih: <b>{format_int_id(meta['jumlah_training'])}</b> ({tr_start}–{tr_end}) | "
                    f"Uji: <b>{format_int_id(meta['jumlah_testing'])}</b> ({te_start}–{te_end})"
                )
            elif "pembagian_data" in meta:
                split_desc = f"<b>{meta['pembagian_data']}</b>"
        except Exception:
            pass

        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-title">Konteks & Desain Eksperimen Penelitian</div>
                <div class="section-subtitle">
                    Klasifikasi biner arah pergerakan harga emas ANTAM 1 gram pada observasi berikutnya
                    (<b>Up</b> jika harga naik, <b>Down</b> jika harga turun; kelas <b>Flat</b> dikeluarkan dari pemodelan).
                </div>
                <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.75rem; font-size:0.86rem; color:#334155;">
                    <div style="background:#F8FAFC; padding:0.7rem 0.85rem; border-radius:8px; border:1px solid #E2E8F0;">
                        <b>Variabel Input (4 Skenario)</b><br/>
                        Gold Price (ANTAM 1g), DCOILBRENTEU (Brent), Kurs (USD/IDR JISDOR), dan DFF (Fed Funds Rate).
                    </div>
                    <div style="background:#F8FAFC; padding:0.7rem 0.85rem; border-radius:8px; border:1px solid #E2E8F0;">
                        <b>Algoritma Klasifikasi</b><br/>
                        Random Forest & XGBoost pada 4 skenario penambahan variabel makroekonomi secara bertahap (8 model) dibanding Baseline Mayoritas.
                    </div>
                    <div style="background:#F8FAFC; padding:0.7rem 0.85rem; border-radius:8px; border:1px solid #E2E8F0;">
                        <b>Skema Evaluasi Kronologis</b><br/>
                        {split_desc}. Metrik: Accuracy, Balanced Accuracy, Macro-F1, Confusion Matrix, dan Permutation Importance.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Grafik Utama: Tren Harga Emas & Distribusi Target
    col_trend, col_dist = st.columns([1.65, 1], gap="medium")
    with col_trend:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        if not df.empty:
            st.plotly_chart(
                plot_gold_price_trend(df, height=390),
                width="stretch",
                config={"displayModeBar": False},
                key="dash_gold_trend",
            )
            st.caption(
                f"Rentang harga historis ({date_range_id}): "
                f"{format_gold_price(summary['min_gold_price'], with_prefix=True)} – "
                f"{format_gold_price(summary['max_gold_price'], with_prefix=True)} | "
                f"Harga terakhir tercatat: {format_gold_price(summary['latest_gold_price'], with_prefix=True)}"
            )
        else:
            st.info("Belum ada data historis pada database.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_dist:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.plotly_chart(
            plot_target_distribution(
                summary["up_count"],
                summary["down_count"],
                summary["flat_count"],
                height=390,
            ),
            width="stretch",
            config={"displayModeBar": False},
            key="dash_target_dist",
        )
        st.caption(
            "Total transisi yang dapat diberi label adalah N - 1 baris karena observasi terakhir tidak memiliki harga hari berikutnya."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Ringkasan Performa Model (Sumber: Excel Asli)
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Ringkasan Performa Model (Hasil Eksperimen Terbaru)</div>'
        f'<div class="section-subtitle">Nilai evaluasi asli dibaca langsung dari <code>{EXPERIMENT_EXCEL_PATH.name}</code> (sheet Evaluasi Model &amp; Baseline).</div>',
        unsafe_allow_html=True,
    )

    try:
        eval_df = load_evaluation_results()
        baseline_df = load_baseline_results()
        best_acc_row = eval_df.loc[eval_df["Accuracy"].idxmax()]
        best_bal_row = eval_df.loc[eval_df["Balanced Accuracy"].idxmax()]
        best_f1_row = eval_df.loc[eval_df["Macro-F1"].idxmax()]

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        with m1:
            render_kpi_card(
                label="Accuracy Tertinggi",
                value=format_metric_id(best_acc_row["Accuracy"], decimals=4),
                subtitle=f"{best_acc_row['Algoritma']} — {best_acc_row['Skenario']}",
                accent="navy",
            )
        with m2:
            render_kpi_card(
                label="Balanced Accuracy Tertinggi",
                value=format_metric_id(best_bal_row["Balanced Accuracy"], decimals=4),
                subtitle=f"{best_bal_row['Algoritma']} — {best_bal_row['Skenario']}",
                accent="navy",
            )
        with m3:
            render_kpi_card(
                label="Macro-F1 Tertinggi",
                value=format_metric_id(best_f1_row["Macro-F1"], decimals=4),
                subtitle=f"{best_f1_row['Algoritma']} — {best_f1_row['Skenario']}",
                accent="gold",
            )
        with m4:
            if not baseline_df.empty:
                b0 = baseline_df.iloc[0]
                render_kpi_card(
                    label="Baseline Mayoritas",
                    value=format_metric_id(b0["Accuracy"], decimals=4),
                    subtitle=(
                        f"Bal. Acc: {format_metric_id(b0['Balanced Accuracy'], 4)} | "
                        f"Macro-F1: {format_metric_id(b0['Macro-F1'], 4)}"
                    ),
                    accent="slate",
                )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.plotly_chart(
            plot_all_metrics_overview(eval_df, height=370, baseline_df=baseline_df),
            width="stretch",
            config={"displayModeBar": False},
            key="dash_metrics_overview",
        )

        display_eval = eval_df.rename(columns={"Algoritma": "Model"}).copy()
        for col in ["Accuracy", "Balanced Accuracy", "Macro-F1"]:
            display_eval[col] = display_eval[col].map(lambda x: format_metric_id(x, decimals=4))
        st.dataframe(display_eval, width="stretch", hide_index=True)

    except Exception as exc:
        st.error(f"Gagal memuat ringkasan evaluasi dari Excel: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)
