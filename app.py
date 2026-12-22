"""Entry point utama Dashboard Skripsi Prediksi Arah Pergerakan Harga Emas ANTAM."""

from __future__ import annotations

import streamlit as st

from config import CSS_PATH, RESEARCH_SHORT_TITLE
from database.db import init_db
from pages import (
    dashboard,
    data_historis,
    evaluasi,
    kontribusi_fitur,
    prediksi,
    riwayat_prediksi,
)

st.set_page_config(
    page_title=f"{RESEARCH_SHORT_TITLE} | Dashboard Skripsi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


MENU_ITEMS = {
    "Dashboard": dashboard.render,
    "Data Historis": data_historis.render,
    "Prediksi": prediksi.render,
    "Evaluasi Model": evaluasi.render,
    "Kontribusi Fitur": kontribusi_fitur.render,
    "Riwayat Prediksi": riwayat_prediksi.render,
}


def main() -> None:
    _load_css()
    init_db()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-badge">Skripsi Analitik Keuangan</div>
                <p class="sidebar-brand-title">Prediksi Arah Harga Emas ANTAM</p>
                <div class="sidebar-brand-sub">Random Forest &amp; XGBoost • Variabel Makroekonomi</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_menu = st.radio(
            "Navigasi Utama",
            options=list(MENU_ITEMS.keys()),
            label_visibility="collapsed",
            key="main_nav_menu",
        )

        st.markdown("---")
        st.markdown(
            """
            <div class="sidebar-meta">
                <strong>Cakupan Model:</strong><br/>
                • 2 Algoritma (RF &amp; XGBoost)<br/>
                • 4 Skenario Fitur (S1–S4)<br/>
                • Target Biner: Up vs Down<br/>
                • Split Kronologis: 1.379 Latih / 395 Uji (batas 07-04-2025)<br/><br/>
                <em>Mode Read-Only untuk file hasil eksperimen &amp; model .pkl asli.</em>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_fn = MENU_ITEMS[selected_menu]
    render_fn()


if __name__ == "__main__":
    main()
