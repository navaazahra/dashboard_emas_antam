"""Halaman 3: Prediksi Interaktif Arah Pergerakan Harga Emas ANTAM (8 Kombinasi Model)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import ALGORITHMS, FEATURE_METADATA, SCENARIOS
from database.db import get_all_historis_df, insert_prediksi
from utils.formatting import (
    format_date_id,
    format_feature_value_id,
    format_percent_id,
)
from utils.model_loader import get_scenario_features, predict_direction
from utils.ui_helpers import render_page_header
from utils.validation import validate_prediction_inputs
from utils.visualization import plot_prediction_probabilities

_PLACEHOLDERS = {
    "Gold Price": "Contoh: 1.700.000",
    "DCOILBRENTEU": "Contoh: 75,32",
    "Kurs": "Contoh: 16.000 atau 16.000,50",
    "DFF": "Contoh: 4,3300",
}


def _get_latest_historical_defaults() -> dict:
    """Mengambil nilai observasi historis terakhir di SQLite sebagai nilai awal form (tanpa info masa depan)."""
    defaults = {k: v["default"] for k, v in FEATURE_METADATA.items()}
    try:
        df = get_all_historis_df()
        if not df.empty:
            last = df.iloc[-1]
            defaults["Gold Price"] = float(last["Gold Price"])
            defaults["DCOILBRENTEU"] = float(last["DCOILBRENTEU"])
            defaults["Kurs"] = float(last["Kurs"])
            defaults["DFF"] = float(last["DFF"])
            defaults["_last_date"] = str(last["Tanggal"])
    except Exception:
        pass
    return defaults


def render() -> None:
    render_page_header(
        kicker="Inferensi Model Tersimpan",
        title="Prediksi Arah Pergerakan Harga Emas ANTAM",
        description=(
            "Pilih algoritma dan skenario fitur untuk menjalankan prediksi arah pergerakan harga emas "
            "pada observasi berikutnya (Up atau Down) menggunakan delapan model .pkl hasil pelatihan skripsi."
        ),
    )

    defaults = _get_latest_historical_defaults()

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title">Konfigurasi Model & Input Fitur</div>'
            '<div class="section-subtitle">'
            'Input otomatis menyesuaikan fitur skenario yang dipilih sesuai urutan saat pelatihan. '
            'Masukkan angka dengan format Indonesia (titik untuk ribuan, koma untuk desimal).'
            '</div>',
            unsafe_allow_html=True,
        )

        algo_choice = st.selectbox(
            "Pilih Algoritma",
            options=list(ALGORITHMS.keys()),
            key="pred_algorithm",
        )

        scenario_codes = list(SCENARIOS.keys())
        scenario_code = st.selectbox(
            "Pilih Skenario Fitur",
            options=scenario_codes,
            format_func=lambda c: SCENARIOS[c]["label"],
            key="pred_scenario",
        )

        sc_info = SCENARIOS[scenario_code]
        features = get_scenario_features(scenario_code)

        st.info(
            f"**{sc_info['label']}** — {sc_info['description']}\n\n"
            f"Urutan fitur model: `{' → '.join(features)}`"
        )

        # Tombol bantu isi dari observasi terakhir historis (opsional, bukan info masa depan)
        if "_last_date" in defaults:
            last_date_id = format_date_id(defaults["_last_date"])
            if st.button(
                f"Gunakan Nilai Observasi Historis Terakhir ({last_date_id})",
                width="stretch",
                key="btn_fill_latest",
            ):
                for feat in features:
                    st.session_state[f"pred_txt_{scenario_code}_{feat}"] = format_feature_value_id(
                        feat, defaults[feat], with_unit=False
                    )
                st.rerun()

        with st.form(key=f"prediction_form_{algo_choice}_{scenario_code}"):
            input_values = {}
            for feat in features:
                meta = FEATURE_METADATA[feat]
                state_key = f"pred_txt_{scenario_code}_{feat}"
                default_str = st.session_state.get(
                    state_key,
                    format_feature_value_id(feat, defaults.get(feat, meta["default"]), with_unit=False),
                )
                val_text = st.text_input(
                    f"{meta['label']} ({meta['unit']})",
                    value=str(default_str),
                    placeholder=_PLACEHOLDERS.get(feat, ""),
                    help=f"{meta['help']} Format Indonesia: {_PLACEHOLDERS.get(feat, '')}.",
                    key=state_key,
                )
                input_values[feat] = val_text

            catatan = st.text_input(
                "Catatan Pengujian (Opsional)",
                placeholder="Contoh: Uji kondisi pasar saat ini",
                key="pred_note",
            )

            submitted = st.form_submit_button(
                "Jalankan Prediksi",
                type="primary",
                width="stretch",
            )

            if submitted:
                ok, errs, cleaned = validate_prediction_inputs(features, input_values)
                if not ok:
                    for e in errs:
                        st.error(e)
                else:
                    try:
                        # Nilai fitur dikirim ke model sebagai float numerik murni dengan skala asli
                        result = predict_direction(
                            algorithm_name=algo_choice,
                            scenario_code=scenario_code,
                            input_values=cleaned,
                        )
                        saved_id = insert_prediksi(
                            algoritma=result["algoritma"],
                            skenario=result["skenario_label"],
                            input_values=result["input_values"],
                            hasil_prediksi=result["hasil_prediksi"],
                            probabilitas_up=result["probabilitas_up"],
                            probabilitas_down=result["probabilitas_down"],
                            probabilitas_prediksi=result["probabilitas_prediksi"],
                            catatan=catatan.strip(),
                        )
                        result["riwayat_id"] = saved_id
                        st.session_state["last_prediction_result"] = result
                        st.success(
                            f"Prediksi selesai dan tersimpan ke Riwayat Prediksi (ID #{saved_id})."
                        )
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat menjalankan prediksi: {exc}")

        st.caption(
            "Catatan teknis: Input berformat Indonesia dikonversi otomatis ke nilai numerik standar "
            "sebelum masuk ke model `.pkl` tanpa pelatihan ulang otomatis. Pemetaan kelas XGBoost tetap Down = 0 dan Up = 1."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        result = st.session_state.get("last_prediction_result")
        if result is None:
            st.markdown(
                """
                <div class="section-card" style="min-height: 360px; display:flex; flex-direction:column; justify-content:center;">
                    <div class="section-title">Hasil Prediksi Model</div>
                    <div class="section-subtitle">
                        Silakan pilih algoritma, skenario, dan masukkan nilai fitur di panel kiri,
                        kemudian klik <b>Jalankan Prediksi</b> untuk melihat hasil klasifikasi arah
                        pergerakan harga emas beserta probabilitas estimasinya.
                    </div>
                    <div class="disclaimer-box">
                        <b>Peringatan Akademik:</b> Seluruh hasil prediksi merupakan estimasi model
                        machine learning untuk tujuan penelitian skripsi dan <b>bukan merupakan rekomendasi
                        atau nasihat investasi</b>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            is_up = result["hasil_prediksi"] == "Up"
            card_cls = "is-up" if is_up else "is-down"
            badge_cls = "pred-badge-up" if is_up else "pred-badge-down"
            arah_desc = (
                "Naik pada observasi berikutnya (Up)"
                if is_up
                else "Turun pada observasi berikutnya (Down)"
            )
            prob_text = (
                format_percent_id(result["probabilitas_prediksi"] * 100, decimals=2)
                if result["probabilitas_prediksi"] is not None
                else "Tidak tersedia"
            )

            st.markdown(
                f"""
                <div class="prediction-result-card {card_cls}">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                            <div class="kpi-label" style="margin-bottom:0.2rem;">Hasil Klasifikasi Model</div>
                            <span class="pred-badge {badge_cls}">{result['hasil_prediksi']}</span>
                        </div>
                        <div style="text-align:right;">
                            <div class="kpi-label" style="margin-bottom:0.1rem;">Probabilitas Kelas Terpilih</div>
                            <div style="font-size:1.45rem; font-weight:700; color:#0F2537;">{prob_text}</div>
                        </div>
                    </div>
                    <p style="margin-top:0.8rem; margin-bottom:0.5rem; font-size:0.9rem; color:#334155;">
                        Model mengestimasi arah pergerakan harga emas ANTAM cenderung <b>{arah_desc}</b>.
                    </p>
                    <hr style="border:none; border-top:1px solid #E2E8F0; margin:0.75rem 0;" />
                    <div style="font-size:0.86rem; color:#334155; line-height:1.65;">
                        <b>ID Riwayat:</b> #{result.get('riwayat_id', '-')}<br/>
                        <b>Algoritma:</b> {result['algoritma']}<br/>
                        <b>Skenario:</b> {result['skenario_label']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

            # Ringkasan Nilai Input
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Rincian Nilai Input</div>', unsafe_allow_html=True)
            in_rows = [
                {
                    "Fitur": feat,
                    "Keterangan": FEATURE_METADATA.get(feat, {}).get("label", feat),
                    "Nilai Input": format_feature_value_id(feat, val, with_unit=True),
                }
                for feat, val in result["input_values"].items()
            ]
            st.dataframe(pd.DataFrame(in_rows), width="stretch", hide_index=True)

            if result["supports_proba"]:
                st.plotly_chart(
                    plot_prediction_probabilities(
                        prob_up=result["probabilitas_up"],
                        prob_down=result["probabilitas_down"],
                        height=195,
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.info("Model yang dipilih tidak menyediakan estimasi probabilitas (`predict_proba`).")

            st.markdown(
                """
                <div class="disclaimer-box">
                    <b>Disclaimer:</b> Hasil di atas semata-mata merupakan <b>estimasi model machine learning</b>
                    berdasarkan pola historis penelitian skripsi dan <b>bukan rekomendasi investasi, ajakan membeli,
                    atau ajakan menjual</b>. Keputusan finansial tetap sepenuhnya berada pada pengguna.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)
