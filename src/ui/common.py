"""Formatação, navegação entre páginas e utilitários compartilhados pela interface."""

from __future__ import annotations

import pandas as pd
import streamlit as st


PAGES = [
    "🏠 Início & Metodologia",
    "🏛️ Panorama Estadual (SP)",
    "🗺️ Análise Municipal Detalhada",
    "🏥 Consulta de UBS",
    "🏙️ Capital SP (96 Distritos)",
]


def fmt_int(val) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_brl(val) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"R$ {float(val):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_num(val, decimals: int = 1, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{float(val):,.{decimals}f}{suffix}".replace(",", "X").replace(".", ",").replace("X", ".")


def clean_text(val: object, default: str = "Não informado") -> str:
    """Converte campo textual tratando None/NaN/string vazia sem exibir 'nan'."""
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    return s


def navigate_to(
    page_name: str,
    city_name: str | None = None,
    ubs_cnes: str | None = None,
) -> None:
    """Callback seguro (`on_click`) para alternar de página e opcionalmente de município ou UBS."""
    st.session_state["nav_page"] = page_name
    if city_name is not None:
        st.session_state["selected_city_name"] = city_name
    if ubs_cnes is not None:
        st.session_state["selected_ubs_cnes"] = str(ubs_cnes).zfill(7)
        st.session_state["ubs_search_query"] = ""
        st.session_state["ubs_filter_city"] = "Todos os 645 municípios"
        st.session_state["ubs_filter_turno"] = "Todos"
