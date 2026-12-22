"""Komponen UI kecil yang digunakan ulang di seluruh halaman dashboard."""

from __future__ import annotations

import html
import streamlit as st


def render_page_header(kicker: str, title: str, description: str) -> None:
    """Menampilkan header halaman bergaya analitik keuangan."""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-header-kicker">{html.escape(kicker)}</div>
            <h1 class="page-header-title">{html.escape(title)}</h1>
            <p class="page-header-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "navy",
) -> None:
    """Menampilkan satu KPI card bergaya profesional."""
    accent_class = ""
    if accent == "gold":
        accent_class = "accent-gold"
    elif accent == "up":
        accent_class = "accent-up"
    elif accent == "down":
        accent_class = "accent-down"
    elif accent == "slate":
        accent_class = "accent-slate"

    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent_class}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
