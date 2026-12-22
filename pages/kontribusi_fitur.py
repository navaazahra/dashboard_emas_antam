"""Halaman 5: Kontribusi Fitur (Permutation Importance XGBoost S3 & S4 dari Excel)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import EXPERIMENT_EXCEL_PATH
from utils.formatting import format_int_id, format_metric_id
from utils.model_loader import load_permutation_results
from utils.ui_helpers import render_kpi_card, render_page_header
from utils.visualization import plot_permutation_importance


def _classify_importance(mean_val: float) -> str:
    if mean_val > 0:
        return "Positif (Berkontribusi)"
    if mean_val < 0:
        return "Negatif (Tidak Meningkatkan / Noise)"
    return "Nol (Tidak Berpengaruh)"


def _prepare_perm_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy().sort_values("Importance Mean", ascending=False).reset_index(drop=True)
    work["Kategori Nilai"] = work["Importance Mean"].apply(_classify_importance)
    display = pd.DataFrame(
        {
            "Variabel": work["Variabel"],
            "Importance Mean": work["Importance Mean"].map(lambda x: format_metric_id(x, decimals=6)),
            "Importance Std": work["Importance Std"].map(lambda x: format_metric_id(x, decimals=6)),
            "Kategori": work["Kategori Nilai"],
        }
    )
    return work, display


def render() -> None:
    render_page_header(
        kicker="Interpretabilitas Model Terbaik",
        title="Kontribusi Fitur (Permutation Importance — XGBoost S3 & S4)",
        description=(
            "Analisis kontribusi prediktif variabel input terhadap performa model terbaik (XGBoost pada Skenario 3 dan Skenario 4) "
            f"berdasarkan metode Permutation Importance. Data dibaca langsung dari sheet 'Permutation Importance' pada file {EXPERIMENT_EXCEL_PATH.name}."
        ),
    )

    try:
        perm_all, perm_s3, perm_s4 = load_permutation_results()
    except Exception as exc:
        st.error(f"Gagal membaca data Permutation Importance dari Excel: {exc}")
        return

    s3_sorted, s3_display = _prepare_perm_table(perm_s3)
    s4_sorted, s4_display = _prepare_perm_table(perm_s4)

    # Ringkasan KPI
    top_s3 = s3_sorted.iloc[0]
    top_s4 = s4_sorted.iloc[0]
    s3_pos_cnt = int((s3_sorted["Importance Mean"] > 0).sum())
    s4_pos_cnt = int((s4_sorted["Importance Mean"] > 0).sum())

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Fitur Tertinggi (XGBoost S3)",
            str(top_s3["Variabel"]),
            f"Mean: {format_metric_id(top_s3['Importance Mean'], 5, signed=True)} "
            f"(± {format_metric_id(top_s3['Importance Std'], 5)})",
            accent="gold",
        )
    with k2:
        render_kpi_card(
            "Fitur Bernilai Positif (S3)",
            f"{format_int_id(s3_pos_cnt)} dari {format_int_id(len(s3_sorted))}",
            "DCOILBRENTEU & Kurs",
            accent="navy",
        )
    with k3:
        render_kpi_card(
            "Fitur Tertinggi (XGBoost S4)",
            str(top_s4["Variabel"]),
            f"Mean: {format_metric_id(top_s4['Importance Mean'], 5, signed=True)} "
            f"(± {format_metric_id(top_s4['Importance Std'], 5)})",
            accent="gold",
        )
    with k4:
        render_kpi_card(
            "Fitur Bernilai Positif (S4)",
            f"{format_int_id(s4_pos_cnt)} dari {format_int_id(len(s4_sorted))}",
            "Hanya DCOILBRENTEU bernilai positif",
            accent="slate",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Grafik berdampingan S3 vs S4
    c_s3, c_s4 = st.columns(2, gap="medium")
    with c_s3:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.plotly_chart(
            plot_permutation_importance(
                perm_s3,
                title="Permutation Importance — XGBoost Skenario 3 (S3)",
                height=350,
            ),
            width="stretch",
            config={"displayModeBar": False},
            key="perm_chart_xgb_s3",
        )
        st.markdown("##### Tabel Nilai Permutation Importance — XGBoost S3")
        st.dataframe(s3_display, width="stretch", hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_s4:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.plotly_chart(
            plot_permutation_importance(
                perm_s4,
                title="Permutation Importance — XGBoost Skenario 4 (S4)",
                height=350,
            ),
            width="stretch",
            config={"displayModeBar": False},
            key="perm_chart_xgb_s4",
        )
        st.markdown("##### Tabel Nilai Permutation Importance — XGBoost S4")
        st.dataframe(s4_display, width="stretch", hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Interpretasi Ilmiah Kontribusi Prediktif Fitur
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Interpretasi Kontribusi Prediktif Fitur</div>'
        '<div class="section-subtitle">Pembacaan hati-hati terhadap nilai positif, mendekati nol, dan negatif beserta simpangan baku (Std).</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        - **Makna Nilai Positif (`Importance Mean > 0`):** Ketika nilai variabel diacak pada data uji, performa
          model menurun sehingga mengindikasikan adanya kontribusi prediktif positif. Pada **XGBoost S3** (model
          dengan performa tertinggi, Accuracy `0,5722` & Macro-F1 `0,5254`), variabel **DCOILBRENTEU** menunjukkan
          kontribusi prediktif terbesar (`+0,050077 ± 0,021167`), diikuti oleh **Kurs** (`+0,007635 ± 0,009851`).
          Pada **XGBoost S4**, **DCOILBRENTEU** tetap menjadi satu-satunya fitur bernilai positif (`+0,046379 ± 0,021126`).
        - **Makna Nilai Mendekati Nol:** Variabel **Gold Price** menunjukkan nilai sangat dekat dengan nol pada
          kedua skenario (`-0,000066 ± 0,000354` di S3 dan `-0,000129 ± 0,000482` di S4), yang menandakan bahwa ketika
          variabel makroekonomi disertakan dalam model pohon keputusan XGBoost, pengacakan nilai `Gold Price` tunggal
          hampir tidak mengubah skor evaluasi pada data uji.
        - **Makna Nilai Negatif (`Importance Mean < 0`):** Pengacakan variabel tidak menurunkan performa, bahkan
          sedikit menaikkan skor uji—mengindikasikan variabel tersebut belum memberi peningkatan generalisasi yang stabil
          (cenderung menjadi *noise* pada periode uji). Hal ini paling tampak pada **DFF** di S4 (`-0,028287 ± 0,009491`)
          serta **Kurs** di S4 (`-0,002143 ± 0,014770`), yang sejalan dengan sedikit menurunnya performa XGBoost dari
          S3 (`Accuracy 0,5722`, `Macro-F1 0,5254`) ke S4 (`Accuracy 0,5671`, `Macro-F1 0,5145`) setelah penambahan `DFF`.
        - **Peran Standar Deviasi (`Importance Std`):** Pada `Kurs` (S3: `± 0,009851`, S4: `± 0,014770`), simpangan
          baku lebih besar daripada nilai rata-ratanya, menandakan kontribusi prediktif `Kurs` relatif bervariasi antar
          pengulangan permutasi dibandingkan `DCOILBRENTEU` yang konsisten positif di atas dua kali simpangan bakunya.
        """
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>Catatan Metodologis Penting:</b> Nilai <i>Permutation Importance</i> hanya menggambarkan
            <b>kontribusi prediktif asosiatif</b> masing-masing variabel di dalam model machine learning terhadap
            data uji penelitian. Hasil ini <b>tidak boleh ditafsirkan sebagai hubungan sebab-akibat (kausalitas)</b>
            antar variabel makroekonomi dan harga emas ANTAM.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
