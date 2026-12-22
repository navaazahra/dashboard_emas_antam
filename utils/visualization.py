"""Utilitas visualisasi interaktif berbasis Plotly bertema analitik keuangan (lokal Indonesia)."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import COLORS
from utils.formatting import (
    format_date_id,
    format_gold_price,
    format_int_id,
    format_metric_id,
    format_percent_id,
)

BASE_FONT = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _apply_financial_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    x_title: str = "",
    y_title: str = "",
) -> go.Figure:
    """Menerapkan gaya layout Plotly yang bersih, konsisten, dan berformat angka lokal Indonesia."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family=BASE_FONT, size=15, color=COLORS["navy_dark"]),
            x=0,
            xanchor="left",
            pad=dict(b=10),
        )
        if title
        else None,
        font=dict(family=BASE_FONT, size=12, color=COLORS["slate"]),
        separators=",.",  # Koma untuk desimal, titik untuk ribuan di seluruh sumbu & hover Plotly
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=COLORS["surface"],
        height=height,
        margin=dict(l=48, r=24, t=46 if title else 24, b=46),
        hoverlabel=dict(
            bgcolor=COLORS["navy_dark"],
            font_size=12,
            font_family=BASE_FONT,
            font_color="#FFFFFF",
        ),
        xaxis=dict(
            title=x_title,
            showgrid=False,
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["slate"]),
        ),
        yaxis=dict(
            title=y_title,
            gridcolor="#EEF2F6",
            zerolinecolor=COLORS["border"],
            tickfont=dict(color=COLORS["slate"]),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.8)",
        ),
    )
    return fig


def plot_gold_price_trend(df: pd.DataFrame, height: int = 400) -> go.Figure:
    """Grafik tren historis harga emas ANTAM 1 gram (hover DD-MM-YYYY & Rupiah lokal Indonesia)."""
    work = df.copy()
    work["Tanggal_dt"] = pd.to_datetime(work["Tanggal"])
    work = work.sort_values("Tanggal_dt")
    hover_dates = work["Tanggal_dt"].apply(format_date_id)
    hover_prices = work["Gold Price"].apply(lambda x: format_gold_price(x, with_prefix=True))
    custom = np.stack([hover_dates, hover_prices], axis=-1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=work["Tanggal_dt"],
            y=work["Gold Price"],
            mode="lines",
            name="Harga Emas ANTAM",
            line=dict(color=COLORS["navy"], width=2.2),
            fill="tozeroy",
            fillcolor="rgba(197, 155, 39, 0.14)",
            customdata=custom,
            hovertemplate="<b>%{customdata[0]}</b><br>Harga Emas: %{customdata[1]}<extra></extra>",
        )
    )

    _apply_financial_layout(
        fig,
        title="Tren Harga Emas ANTAM 1 Gram",
        height=height,
        x_title="Tanggal (DD-MM-YYYY)",
        y_title="Harga (Rp / gram)",
    )
    fig.update_layout(
        title=dict(
            text="Tren Harga Emas ANTAM 1 Gram",
            font=dict(family=BASE_FONT, size=15, color=COLORS["navy_dark"]),
            x=0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        margin=dict(l=48, r=24, t=88, b=46),
    )
    fig.update_yaxes(tickprefix="Rp ", tickformat=",.0f")
    fig.update_xaxes(
        tickformat="%d-%m-%Y",
        rangeselector=dict(
            x=0,
            xanchor="left",
            y=1.04,
            yanchor="bottom",
            bgcolor="#F1F5F9",
            activecolor=COLORS["gold_soft"],
            bordercolor=COLORS["border"],
            borderwidth=1,
            font=dict(size=11, color=COLORS["navy_dark"]),
            buttons=[
                dict(count=6, label="6B", step="month", stepmode="backward"),
                dict(count=1, label="1T", step="year", stepmode="backward"),
                dict(count=3, label="3T", step="year", stepmode="backward"),
                dict(step="all", label="Semua"),
            ],
        ),
    )
    return fig


def plot_target_distribution(
    up_count: int,
    down_count: int,
    flat_count: int,
    height: int = 400,
) -> go.Figure:
    """Grafik batang distribusi kelas target Up, Down, dan Flat."""
    categories = ["Up (Naik)", "Down (Turun)", "Flat (Tetap)"]
    values = [up_count, down_count, flat_count]
    total = sum(values) if sum(values) > 0 else 1
    pcts = [v / total * 100 for v in values]
    colors = [COLORS["up"], COLORS["down"], COLORS["flat"]]
    notes = [
        "Digunakan dalam pemodelan biner",
        "Digunakan dalam pemodelan biner",
        "Dikeluarkan dari pemodelan",
    ]

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=values,
            marker=dict(color=colors, line=dict(width=0)),
            text=[
                f"<b>{format_int_id(v)}</b><br>({format_percent_id(p, decimals=1)})"
                for v, p in zip(values, pcts)
            ],
            textposition="outside",
            customdata=list(zip([format_int_id(v) for v in values], notes)),
            hovertemplate="<b>%{x}</b><br>Jumlah: %{customdata[0]} observasi<br>Status: %{customdata[1]}<extra></extra>",
            width=0.52,
        )
    )
    _apply_financial_layout(
        fig,
        title="Distribusi Kelas Arah Pergerakan Harga",
        height=height,
        x_title="Kelas Target",
        y_title="Jumlah Observasi",
    )
    max_val = max(values) if values else 10
    fig.update_yaxes(range=[0, max_val * 1.22], tickformat=",.0f")
    return fig


def plot_model_comparison_bar(
    eval_df: pd.DataFrame,
    metric: str = "Accuracy",
    height: int = 380,
    baseline_value: float | None = None,
) -> go.Figure:
    """Grafik perbandingan performa Random Forest vs XGBoost pada Skenario S1–S4 (+ garis acuan Baseline)."""
    fig = go.Figure()
    algo_colors = {
        "Random Forest": COLORS["navy"],
        "XGBoost": COLORS["gold"],
    }

    for algo in ["Random Forest", "XGBoost"]:
        sub = eval_df[eval_df["Algoritma"] == algo]
        labels_id = [format_metric_id(v, 4) for v in sub[metric]]
        fig.add_trace(
            go.Bar(
                name=algo,
                x=sub["Skenario"],
                y=sub[metric],
                marker_color=algo_colors.get(algo, COLORS["navy_light"]),
                text=labels_id,
                textposition="outside",
                customdata=labels_id,
                hovertemplate=(
                    f"<b>{algo}</b><br>%{{x}}<br>{metric}: %{{customdata}}<extra></extra>"
                ),
            )
        )

    if baseline_value is not None:
        fig.add_hline(
            y=float(baseline_value),
            line_width=1.8,
            line_dash="dash",
            line_color="#B91C1C",
            annotation_text=f"Baseline Mayoritas: {format_metric_id(baseline_value, 4)}",
            annotation_position="top left",
            annotation_font=dict(size=11, color="#B91C1C"),
        )

    _apply_financial_layout(
        fig,
        title=f"Perbandingan {metric} per Skenario (Random Forest vs XGBoost)",
        height=height,
        x_title="Skenario Eksperimen",
        y_title=metric,
    )
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    max_val = float(eval_df[metric].max()) if not eval_df.empty else 1.0
    if baseline_value is not None:
        max_val = max(max_val, float(baseline_value))
    fig.update_yaxes(range=[0, min(1.0, max_val * 1.24)], tickformat=".2f")
    return fig


def plot_all_metrics_overview(
    eval_df: pd.DataFrame,
    height: int = 410,
    baseline_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Grafik multi-metrik (Accuracy, Balanced Accuracy, Macro-F1) untuk 8 eksperimen + Baseline Mayoritas."""
    work = eval_df.copy()
    work["Eksperimen"] = work["Algoritma"].replace(
        {"Random Forest": "RF", "XGBoost": "XGB"}
    ) + " - " + work["Skenario"].str.replace("Skenario ", "S")

    has_baseline = baseline_df is not None and not baseline_df.empty
    if has_baseline:
        b0 = baseline_df.iloc[0]
        base_row = pd.DataFrame(
            [
                {
                    "Eksperimen": "Baseline",
                    "Accuracy": float(b0["Accuracy"]),
                    "Balanced Accuracy": float(b0["Balanced Accuracy"]),
                    "Macro-F1": float(b0["Macro-F1"]),
                }
            ]
        )
        work = pd.concat([work, base_row], ignore_index=True)

    metric_colors = {
        "Accuracy": COLORS["navy"],
        "Balanced Accuracy": COLORS["navy_light"],
        "Macro-F1": COLORS["gold"],
    }

    fig = go.Figure()
    for metric in ["Accuracy", "Balanced Accuracy", "Macro-F1"]:
        vals_id = [format_metric_id(v, 4) for v in work[metric]]
        fig.add_trace(
            go.Bar(
                name=metric,
                x=work["Eksperimen"],
                y=work[metric],
                marker_color=metric_colors[metric],
                customdata=vals_id,
                hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{customdata}}<extra></extra>",
            )
        )

    if has_baseline:
        # Pemisah vertikal tipis antara 8 eksperimen model dan Baseline Mayoritas
        fig.add_vline(
            x=len(work) - 1.5,
            line_width=1.4,
            line_dash="dot",
            line_color="#94A3B8",
        )

    title_text = (
        "Ringkasan Seluruh Metrik Evaluasi (8 Eksperimen & Baseline Mayoritas)"
        if has_baseline
        else "Ringkasan Seluruh Metrik Evaluasi (8 Eksperimen)"
    )
    _apply_financial_layout(
        fig,
        title=title_text,
        height=height,
        x_title="Model & Skenario",
        y_title="Skor Metrik",
    )
    fig.update_layout(barmode="group", bargap=0.22)
    max_val = float(work[["Accuracy", "Balanced Accuracy", "Macro-F1"]].max().max()) if not work.empty else 0.7
    fig.update_yaxes(range=[0, min(1.0, max_val * 1.22)], tickformat=".2f")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    labels: List[str] | None = None,
    height: int = 310,
) -> go.Figure:
    """Heatmap Confusion Matrix interaktif dengan jumlah dan persentase baris berformat Indonesia."""
    if labels is None:
        labels = ["Down", "Up"]

    cm_arr = np.asarray(cm)
    annotations = []

    for i in range(cm_arr.shape[0]):
        row_sum = cm_arr[i].sum() if cm_arr[i].sum() > 0 else 1
        for j in range(cm_arr.shape[1]):
            val = int(cm_arr[i, j])
            pct_row = val / row_sum * 100
            text_color = "#FFFFFF" if val > cm_arr.max() * 0.52 else COLORS["navy_dark"]
            annotations.append(
                dict(
                    x=labels[j],
                    y=labels[i],
                    text=f"<b>{format_int_id(val)}</b><br><span style='font-size:11px'>({format_percent_id(pct_row, 1)})</span>",
                    showarrow=False,
                    font=dict(family=BASE_FONT, size=14, color=text_color),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_arr,
            x=labels,
            y=labels,
            colorscale=[
                [0.0, "#F1F5F9"],
                [0.35, "#BFD7EA"],
                [0.7, "#2C5282"],
                [1.0, "#0F2537"],
            ],
            showscale=False,
            hovertemplate="Aktual: <b>%{y}</b><br>Prediksi: <b>%{x}</b><br>Jumlah: <b>%{z}</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family=BASE_FONT, size=13.5, color=COLORS["navy_dark"]),
            x=0.5,
            xanchor="center",
        ),
        separators=",.",
        annotations=annotations,
        xaxis=dict(title="Prediksi", side="bottom", tickfont=dict(color=COLORS["navy_dark"])),
        yaxis=dict(
            title="Aktual",
            autorange="reversed",
            tickfont=dict(color=COLORS["navy_dark"]),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=COLORS["surface"],
        height=height,
        margin=dict(l=55, r=20, t=42, b=45),
        font=dict(family=BASE_FONT, size=12, color=COLORS["slate"]),
    )
    return fig


def plot_permutation_importance(
    perm_df: pd.DataFrame,
    title: str,
    height: int = 340,
) -> go.Figure:
    """Grafik horizontal Permutation Importance (Mean ± Std) dengan garis nol berformat Indonesia."""
    work = perm_df.copy().sort_values("Importance Mean", ascending=True)

    bar_colors = []
    for val in work["Importance Mean"]:
        if val > 0:
            bar_colors.append(COLORS["navy"])
        elif val < 0:
            bar_colors.append("#B91C1C")
        else:
            bar_colors.append(COLORS["flat"])

    text_vals = [format_metric_id(v, 4, signed=True) for v in work["Importance Mean"]]
    custom_data = [
        [format_metric_id(m, 5, signed=True), format_metric_id(s, 5)]
        for m, s in zip(work["Importance Mean"], work["Importance Std"])
    ]

    fig = go.Figure(
        go.Bar(
            y=work["Variabel"],
            x=work["Importance Mean"],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0)),
            error_x=dict(
                type="data",
                array=work["Importance Std"],
                color=COLORS["gold"],
                thickness=2,
                width=5,
            ),
            text=text_vals,
            textposition="outside",
            customdata=custom_data,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Importance Mean: %{customdata[0]}<br>"
                "Importance Std: ±%{customdata[1]}<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=0,
        line_width=1.6,
        line_dash="dash",
        line_color=COLORS["slate"],
    )

    _apply_financial_layout(
        fig,
        title=title,
        height=height,
        x_title="Importance Mean (± Std)",
        y_title="Variabel",
    )

    vals_plus = (work["Importance Mean"] + work["Importance Std"]).max()
    vals_minus = (work["Importance Mean"] - work["Importance Std"]).min()
    pad = max(0.012, (vals_plus - vals_minus) * 0.28)
    fig.update_xaxes(range=[min(-0.01, vals_minus - pad), max(0.01, vals_plus + pad)], tickformat=".3f")
    return fig


def plot_prediction_probabilities(prob_up: float, prob_down: float, height: int = 190) -> go.Figure:
    """Grafik batang horizontal probabilitas prediksi Up vs Down berformat Indonesia."""
    p_down_txt = format_percent_id(prob_down * 100, decimals=2)
    p_up_txt = format_percent_id(prob_up * 100, decimals=2)

    fig = go.Figure(
        go.Bar(
            y=["Down (Turun)", "Up (Naik)"],
            x=[prob_down * 100, prob_up * 100],
            orientation="h",
            marker_color=[COLORS["down"], COLORS["up"]],
            text=[f"<b>{p_down_txt}</b>", f"<b>{p_up_txt}</b>"],
            textposition="outside",
            customdata=[p_down_txt, p_up_txt],
            hovertemplate="<b>%{y}</b>: %{customdata}<extra></extra>",
            width=0.5,
        )
    )
    _apply_financial_layout(
        fig,
        title="Probabilitas Estimasi Model",
        height=height,
        x_title="Probabilitas (%)",
        y_title="",
    )
    fig.update_xaxes(range=[0, 118], ticksuffix="%")
    return fig
