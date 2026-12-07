"""Utilitários internos de formatação e escape usados pelos gráficos e mapas."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd


def _clean_str(val: object, default: str = "Não informado") -> str:
    """Converte campo textual tratando None/NaN/string vazia sem exibir 'nan'."""
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    return s


def _esc(val: object, default: str = "Não informado") -> str:
    """Limpa e escapa HTML de qualquer texto inserido em popups/tooltips Folium."""
    return html.escape(_clean_str(val, default))


def _safe_int(val: object, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _fmt_address(row: pd.Series) -> str:
    logr = _clean_str(row.get("logradouro"), "")
    num = _clean_str(row.get("numero"), "")
    addr = f"{logr}, {num}".strip(", ")
    return html.escape(addr) if addr else "Não informado"
