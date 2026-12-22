"""Halaman 4: Evaluasi Model (Nilai Asli dari Excel + Baseline + Grafik Perbandingan + Confusion Matrix)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import EXPERIMENT_EXCEL_PATH
from utils.formatting import format_date_id, format_int_id, format_metric_id
from utils.model_loader import (
    load_all_confusion_matrices,
    load_baseline_results,
    load_evaluation_results,
    load_metadata,
)
from utils.ui_helpers import render_kpi_card, render_page_header
from utils.visualization import (
    plot_all_metrics_overview,
    plot_confusion_matrix,
    plot_model_comparison_bar,
)


def render() -> None:
    render_page_header(
        kicker="Hasil Eksperimen Terbaru",
        title="Evaluasi Performa Model",
        description=(
            f"Perbandingan kinerja delapan eksperimen (Random Forest & XGBoost pada Skenario S1 hingga S4) "
            f"beserta pembanding Baseline Mayoritas. Seluruh nilai Accuracy, Balanced Accuracy, Macro-F1, "
            f"dan Confusion Matrix dibaca langsung dari file {EXPERIMENT_EXCEL_PATH.name} tanpa diubah atau dihitung ulang."
        ),
    )

    try:
        eval_df = load_evaluation_results()
        baseline_df = load_baseline_results()
    except Exception as exc:
        st.error(f"Gagal membaca file {EXPERIMENT_EXCEL_PATH.name}: {exc}")
        return

    # KPI Ringkas
    best_acc = eval_df.loc[eval_df["Accuracy"].idxmax()]
    best_bal = eval_df.loc[eval_df["Balanced Accuracy"].idxmax()]
    best_f1 = eval_df.loc[eval_df["Macro-F1"].idxmax()]
    base_row = baseline_df.iloc[0] if not baseline_df.empty else None

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Accuracy Tertinggi",
            format_metric_id(best_acc["Accuracy"], decimals=4),
            f"{best_acc['Algoritma']} ({best_acc['Skenario']})",
            accent="navy",
        )
    with k2:
        render_kpi_card(
            "Balanced Accuracy Tertinggi",
            format_metric_id(best_bal["Balanced Accuracy"], decimals=4),
            f"{best_bal['Algoritma']} ({best_bal['Skenario']})",
            accent="navy",
        )
    with k3:
        render_kpi_card(
            "Macro-F1 Tertinggi",
            format_metric_id(best_f1["Macro-F1"], decimals=4),
            f"{best_f1['Algoritma']} ({best_f1['Skenario']})",
            accent="gold",
        )
    with k4:
        if base_row is not None:
            render_kpi_card(
                "Baseline Mayoritas",
                f"Acc {format_metric_id(base_row['Accuracy'], 4)}",
                (
                    f"Bal. Acc {format_metric_id(base_row['Balanced Accuracy'], 4)} | "
                    f"Macro-F1 {format_metric_id(base_row['Macro-F1'], 4)}"
                ),
                accent="slate",
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Tabel 8 Eksperimen + Baseline
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Tabel Evaluasi Delapan Eksperimen &amp; Baseline Mayoritas (Data Asli Excel)</div>'
        '<div class="section-subtitle">Menampilkan Accuracy, Balanced Accuracy, dan Macro-F1 untuk seluruh kombinasi model, skenario, serta Baseline Mayoritas.</div>',
        unsafe_allow_html=True,
    )

    table_df = eval_df.rename(columns={"Algoritma": "Model", "Fitur": "Variabel Fitur"}).copy()
    if base_row is not None:
        base_entry = pd.DataFrame(
            [
                {
                    "Model": str(base_row["Model"]),
                    "Skenario": "-",
                    "Variabel Fitur": "Prediksi kelas mayoritas (tanpa fitur)",
                    "Accuracy": float(base_row["Accuracy"]),
                    "Balanced Accuracy": float(base_row["Balanced Accuracy"]),
                    "Macro-F1": float(base_row["Macro-F1"]),
                }
            ]
        )
        table_df = pd.concat([table_df, base_entry], ignore_index=True)

    for col in ["Accuracy", "Balanced Accuracy", "Macro-F1"]:
        table_df[col] = table_df[col].map(lambda x: format_metric_id(x, decimals=4))

    st.dataframe(table_df, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Grafik Perbandingan Performa
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Grafik Perbandingan Performa Model</div>'
        '<div class="section-subtitle">Pilih metrik untuk membandingkan Random Forest dan XGBoost pada S1 sampai S4 terhadap garis acuan Baseline Mayoritas.</div>',
        unsafe_allow_html=True,
    )

    metric_choice = st.radio(
        "Pilih Metrik Perbandingan:",
        options=["Accuracy", "Balanced Accuracy", "Macro-F1", "Semua Metrik"],
        horizontal=True,
        key="eval_metric_choice",
    )

    if metric_choice == "Semua Metrik":
        st.plotly_chart(
            plot_all_metrics_overview(eval_df, height=410, baseline_df=baseline_df),
            width="stretch",
            config={"displayModeBar": False},
            key="eval_chart_all_metrics",
        )
    else:
        metric_slug = metric_choice.lower().replace(" ", "_").replace("-", "_")
        base_val = float(base_row[metric_choice]) if base_row is not None and metric_choice in base_row else None
        st.plotly_chart(
            plot_model_comparison_bar(
                eval_df,
                metric=metric_choice,
                height=390,
                baseline_value=base_val,
            ),
            width="stretch",
            config={"displayModeBar": False},
            key=f"eval_chart_metric_{metric_slug}",
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # Confusion Matrix 8 Eksperimen (dibaca langsung dari sheet 'Confusion Matrix' Excel)
    test_info_text = "395 observasi uji"
    try:
        meta = load_metadata()
        if "jumlah_testing" in meta:
            te_start = format_date_id(str(meta.get("tanggal_testing_awal", ""))[:10])
            te_end = format_date_id(str(meta.get("tanggal_testing_akhir", ""))[:10])
            test_info_text = f"{format_int_id(meta['jumlah_testing'])} observasi uji ({te_start} s.d. {te_end})"
    except Exception:
        pass

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Confusion Matrix Setiap Eksperimen (8 Model)</div>'
        '<div class="section-subtitle">'
        f'Dibaca langsung dari sheet <code>Confusion Matrix</code> pada <code>{EXPERIMENT_EXCEL_PATH.name}</code> '
        f'({test_info_text}).'
        '</div>',
        unsafe_allow_html=True,
    )

    try:
        cm_dict = load_all_confusion_matrices()

        tab_rf, tab_xgb, tab_all = st.tabs(
            ["Random Forest (S1–S4)", "XGBoost (S1–S4)", "Tampilkan Semua (8 Eksperimen)"]
        )

        def _render_cm_grid(algo_name: str, key_prefix: str = "cm") -> None:
            algo_slug = "rf" if algo_name == "Random Forest" else "xgb"
            scenarios = [
                ("S1", "Skenario 1", "s1"),
                ("S2", "Skenario 2", "s2"),
                ("S3", "Skenario 3", "s3"),
                ("S4", "Skenario 4", "s4"),
            ]
            row1 = st.columns(2, gap="medium")
            row2 = st.columns(2, gap="medium")
            slots = [row1[0], row1[1], row2[0], row2[1]]
            for slot, (sc_code, sc_title, sc_slug) in zip(slots, scenarios):
                with slot:
                    info = cm_dict[(algo_name, sc_code)]
                    metric_row = eval_df[
                        (eval_df["Algoritma"] == algo_name) & (eval_df["Skenario"] == sc_code)
                    ].iloc[0]
                    st.plotly_chart(
                        plot_confusion_matrix(
                            info["cm"],
                            title=f"{algo_name} — {sc_title} ({sc_code})",
                            labels=info["labels"],
                            height=300,
                        ),
                        width="stretch",
                        config={"displayModeBar": False},
                        key=f"{key_prefix}_{algo_slug}_{sc_slug}",
                    )
                    st.caption(
                        f"Acc: **{format_metric_id(metric_row['Accuracy'], 4)}** | "
                        f"Bal. Acc: **{format_metric_id(metric_row['Balanced Accuracy'], 4)}** | "
                        f"Macro-F1: **{format_metric_id(metric_row['Macro-F1'], 4)}** "
                        f"(TN={format_int_id(info['tn_down'])}, FP={format_int_id(info['fp_up'])}, "
                        f"FN={format_int_id(info['fn_down'])}, TP={format_int_id(info['tp_up'])})"
                    )

        with tab_rf:
            _render_cm_grid("Random Forest", key_prefix="cm")

        with tab_xgb:
            _render_cm_grid("XGBoost", key_prefix="cm")

        with tab_all:
            st.markdown("##### Random Forest")
            _render_cm_grid("Random Forest", key_prefix="cm_all")
            st.markdown("---")
            st.markdown("##### XGBoost")
            _render_cm_grid("XGBoost", key_prefix="cm_all")

    except Exception as exc:
        st.error(f"Gagal memuat Confusion Matrix: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)
