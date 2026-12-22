"""Utilitas pemuatan model .pkl, inferensi prediksi, serta pembacaan hasil evaluasi, CM, baseline, dan permutation dari Excel."""

from __future__ import annotations

from functools import lru_cache
import json
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from config import (
    ALGORITHMS,
    CLASS_MAPPING,
    EXCEL_SHEETS,
    EXPERIMENT_EXCEL_PATH,
    METADATA_PATH,
    MODEL_DIR,
    SCENARIOS,
)


@lru_cache(maxsize=1)
def load_metadata() -> Dict[str, Any]:
    """Memuat metadata.json (atau fallback metadata.pkl) dari folder semua_model secara read-only."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"File metadata model tidak ditemukan: {METADATA_PATH}")
    if METADATA_PATH.suffix.lower() == ".json":
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return joblib.load(METADATA_PATH)


def get_scenario_features(scenario_code: str) -> List[str]:
    """Mengambil urutan fitur resmi untuk skenario dari metadata.json (fallback ke config)."""
    try:
        meta = load_metadata()
        for key in ("fitur_skenario", "skenario"):
            if key in meta and scenario_code in meta[key]:
                return list(meta[key][scenario_code])
    except Exception:
        pass
    if scenario_code not in SCENARIOS:
        raise ValueError(f"Kode skenario tidak dikenal: {scenario_code}")
    return list(SCENARIOS[scenario_code]["features"])


def _load_joblib_with_xgb_fallback(model_path) -> Any:
    """
    Memuat file .pkl dengan joblib.load().
    Jika file XGBoost .pkl berasal dari environment berbeda (mis. Linux Colab ke Windows)
    dan gagal pada XGBoosterUnserializeFromBuffer ('input stream corrupted'),
    fallback secara read-only mengekstrak objek UBJSON 'Model' dari buffer Booster
    sehingga seluruh bobot pohon, fitur, dan kelas tetap 100% identik tanpa mengubah file asli.
    """
    try:
        return joblib.load(model_path)
    except xgb.core.XGBoostError as exc:
        if "input stream corrupted" not in str(exc).lower():
            raise

    orig_setstate = xgb.Booster.__setstate__

    def _safe_booster_setstate(self: xgb.Booster, state: Dict[str, Any]) -> None:
        try:
            orig_setstate(self, state)
        except xgb.core.XGBoostError:
            raw_buf = state.get("handle")
            if raw_buf is None:
                raise
            raw_bytes = bytes(raw_buf)
            marker = b"\x05Model{"
            m_pos = raw_bytes.find(marker)
            if m_pos == -1:
                raise
            model_ubj = bytearray(raw_bytes[m_pos + len(marker) - 1 : -1])
            fresh = xgb.Booster()
            fresh.load_model(model_ubj)
            new_state = dict(state)
            new_state["handle"] = fresh.handle
            fresh.handle = None
            self.__dict__.update(new_state)

    xgb.Booster.__setstate__ = _safe_booster_setstate
    try:
        return joblib.load(model_path)
    finally:
        xgb.Booster.__setstate__ = orig_setstate


@lru_cache(maxsize=16)
def load_model(algorithm_name: str, scenario_code: str) -> Any:
    """Memuat model .pkl yang sesuai dari folder semua_model tanpa mengubah atau melatih ulang."""
    if algorithm_name not in ALGORITHMS:
        raise ValueError(f"Algoritma tidak dikenal: {algorithm_name}")
    if scenario_code not in SCENARIOS:
        raise ValueError(f"Skenario tidak dikenal: {scenario_code}")

    prefix = ALGORITHMS[algorithm_name]
    model_path = MODEL_DIR / f"{prefix}_{scenario_code}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")
    return _load_joblib_with_xgb_fallback(model_path)


def _normalize_class_label(raw_pred: Any, algorithm_name: str) -> str:
    """
    Menormalisasi output prediksi model ke label 'Up' atau 'Down'.
    Untuk XGBoost (dan output numerik 0/1): Down = 0, Up = 1 sesuai aturan penelitian.
    """
    if isinstance(raw_pred, (np.integer, int)):
        return CLASS_MAPPING[int(raw_pred)]
    if isinstance(raw_pred, (np.floating, float)) and raw_pred in (0.0, 1.0):
        return CLASS_MAPPING[int(raw_pred)]

    text = str(raw_pred).strip()
    if text in ("0", "Down", "down", "DOWN"):
        return "Down"
    if text in ("1", "Up", "up", "UP"):
        return "Up"
    raise ValueError(
        f"Label prediksi tidak dikenali dari model {algorithm_name}: {raw_pred!r}"
    )


def _extract_probabilities(
    model: Any,
    input_df: pd.DataFrame,
    algorithm_name: str,
) -> Tuple[Optional[float], Optional[float]]:
    """Mengekstrak (prob_down, prob_up) jika model mendukung predict_proba."""
    if not hasattr(model, "predict_proba"):
        return None, None

    proba = model.predict_proba(input_df)[0]
    classes = getattr(model, "classes_", None)

    prob_down: Optional[float] = None
    prob_up: Optional[float] = None

    if classes is not None and len(classes) == len(proba):
        for cls_val, p in zip(classes, proba):
            label = _normalize_class_label(cls_val, algorithm_name)
            if label == "Down":
                prob_down = float(p)
            elif label == "Up":
                prob_up = float(p)
    elif len(proba) == 2:
        prob_down = float(proba[0])
        prob_up = float(proba[1])

    return prob_down, prob_up


def predict_direction(
    algorithm_name: str,
    scenario_code: str,
    input_values: Dict[str, float],
) -> Dict[str, Any]:
    """
    Menjalankan prediksi arah pergerakan harga emas (Up / Down) menggunakan model .pkl
    dengan memastikan fitur dan urutan kolom 100% sesuai dengan saat training.
    """
    model = load_model(algorithm_name, scenario_code)
    expected_features = get_scenario_features(scenario_code)

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None:
        model_feature_list = [str(f) for f in model_features]
        if model_feature_list != expected_features:
            expected_features = model_feature_list

    missing = [f for f in expected_features if f not in input_values]
    if missing:
        raise ValueError(f"Fitur input berikut belum diisi: {', '.join(missing)}")

    ordered_inputs = {f: float(input_values[f]) for f in expected_features}
    input_df = pd.DataFrame([ordered_inputs], columns=expected_features)

    raw_pred = model.predict(input_df)[0]
    predicted_label = _normalize_class_label(raw_pred, algorithm_name)

    prob_down, prob_up = _extract_probabilities(model, input_df, algorithm_name)
    prob_pred: Optional[float] = None
    if predicted_label == "Up" and prob_up is not None:
        prob_pred = prob_up
    elif predicted_label == "Down" and prob_down is not None:
        prob_pred = prob_down

    return {
        "algoritma": algorithm_name,
        "skenario_code": scenario_code,
        "skenario_name": SCENARIOS[scenario_code]["name"],
        "skenario_label": SCENARIOS[scenario_code]["label"],
        "features_used": expected_features,
        "input_values": ordered_inputs,
        "hasil_prediksi": predicted_label,
        "probabilitas_up": prob_up,
        "probabilitas_down": prob_down,
        "probabilitas_prediksi": prob_pred,
        "supports_proba": prob_up is not None and prob_down is not None,
    }


# =============================================================================
# PEMBACAAN HASIL EKSPERIMEN ASLI DARI EXCEL (READ-ONLY — TANPA PERHITUNGAN ULANG)
# =============================================================================


def _normalize_scenario_code(raw_val: Any) -> str:
    """Menormalisasi kode skenario ('S1' atau 'Skenario 1') menjadi 'S1'..'S4'."""
    text = str(raw_val).strip()
    if text in SCENARIOS:
        return text
    for code, info in SCENARIOS.items():
        if text.lower() == info["name"].lower():
            return code
    return text


@lru_cache(maxsize=1)
def load_evaluation_results() -> pd.DataFrame:
    """
    Membaca sheet 'Evaluasi Model' dari hasil_eksperimen_jaic.xlsx secara langsung.
    Kolom dinormalisasi menjadi: Algoritma, Skenario (S1..S4), Fitur, Accuracy, Balanced Accuracy, Macro-F1.
    Seluruh nilai metrik dipertahankan persis sama dengan Excel.
    """
    if not EXPERIMENT_EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan: {EXPERIMENT_EXCEL_PATH}"
        )
    df = pd.read_excel(
        EXPERIMENT_EXCEL_PATH,
        sheet_name=EXCEL_SHEETS["evaluasi"],
        engine="openpyxl",
    )
    if "Model" in df.columns and "Algoritma" not in df.columns:
        df = df.rename(columns={"Model": "Algoritma"})
    df["Skenario"] = df["Skenario"].apply(_normalize_scenario_code)
    if "Fitur" not in df.columns:
        df["Fitur"] = df["Skenario"].map(
            lambda c: ", ".join(SCENARIOS[c]["features"]) if c in SCENARIOS else ""
        )
    return df


@lru_cache(maxsize=1)
def load_baseline_results() -> pd.DataFrame:
    """Membaca sheet 'Baseline' (Baseline Mayoritas) dari hasil_eksperimen_jaic.xlsx."""
    if not EXPERIMENT_EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan: {EXPERIMENT_EXCEL_PATH}"
        )
    return pd.read_excel(
        EXPERIMENT_EXCEL_PATH,
        sheet_name=EXCEL_SHEETS["baseline"],
        engine="openpyxl",
    )


@lru_cache(maxsize=1)
def load_permutation_results() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Membaca sheet 'Permutation Importance' dari hasil_eksperimen_jaic.xlsx.
    Mengembalikan (perm_all_df, perm_s3_df, perm_s4_df) untuk XGBoost S3 & S4.
    """
    if not EXPERIMENT_EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan: {EXPERIMENT_EXCEL_PATH}"
        )
    perm_all = pd.read_excel(
        EXPERIMENT_EXCEL_PATH,
        sheet_name=EXCEL_SHEETS["permutation"],
        engine="openpyxl",
    )
    perm_all["Skenario"] = perm_all["Skenario"].apply(_normalize_scenario_code)
    perm_s3 = perm_all[perm_all["Skenario"] == "S3"].reset_index(drop=True)
    perm_s4 = perm_all[perm_all["Skenario"] == "S4"].reset_index(drop=True)
    return perm_all, perm_s3, perm_s4


@lru_cache(maxsize=1)
def load_all_confusion_matrices() -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Membaca Confusion Matrix 8 eksperimen LANGSUNG dari sheet 'Confusion Matrix'
    pada file hasil_eksperimen_jaic.xlsx (tanpa menghitung ulang).
    Key dictionary: (Algoritma, Skenario_Code), mis. ('Random Forest', 'S1').
    """
    if not EXPERIMENT_EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan: {EXPERIMENT_EXCEL_PATH}"
        )
    cm_df = pd.read_excel(
        EXPERIMENT_EXCEL_PATH,
        sheet_name=EXCEL_SHEETS["confusion_matrix"],
        engine="openpyxl",
    )
    model_col = "Model" if "Model" in cm_df.columns else "Algoritma"

    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for _, row in cm_df.iterrows():
        algo_name = str(row[model_col]).strip()
        sc_code = _normalize_scenario_code(row["Skenario"])
        tn_down = int(row["Actual Down - Predicted Down"])
        fp_up = int(row["Actual Down - Predicted Up"])
        fn_down = int(row["Actual Up - Predicted Down"])
        tp_up = int(row["Actual Up - Predicted Up"])
        cm = np.array([[tn_down, fp_up], [fn_down, tp_up]], dtype=int)
        results[(algo_name, sc_code)] = {
            "cm": cm,
            "labels": ["Down", "Up"],
            "n_test": int(cm.sum()),
            "tn_down": tn_down,
            "fp_up": fp_up,
            "fn_down": fn_down,
            "tp_up": tp_up,
        }
    return results
