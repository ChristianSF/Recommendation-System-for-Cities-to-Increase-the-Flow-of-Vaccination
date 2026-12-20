"""VacinaSP AI — Sistema Inteligente de Recomendação para Expansão do Fluxo de Vacinação (SP).

Navegação em 5 páginas integradas:
1. Início & Metodologia: explica visualmente Voronoi, Fecho Convexo (Convex Hull),
   Índice de Prioridade Vacinal (IPV 0–100), Eficiência Fiscal (SICONFI),
   Vigilância de 15 Doenças Imunopreveníveis e Google Gemini AI.
2. Panorama Estadual (SP — 645 Municípios): mapa coroplético interativo de todo o estado,
   ranking de prioridade de investimento (IPV), filtros por porte populacional,
   ajuste ANS (população SUS-dependente), autocorrelação espacial (Moran's I / LISA) e
   matriz de correlações (Spearman).
3. Análise Municipal Detalhada: mapa Folium interativo com Voronoi recortado e
   vacinas por posto (UBS), série histórica 2020–2026, quadrante de eficiência fiscal,
   painel 15 doenças × vacinas, benchmark kNN e Plano de Ação estruturado com Google Gemini AI.
4. Consulta de UBS: busca por nome, CNES, bairro, endereço, CEP ou distrito entre todas as
   UBS/Postos SUS de SP, com ficha CNES, mapa de entorno, Voronoi e histórico do posto.
5. Capital SP (96 Distritos): recorte intra-municipal com coordenadas refinadas (GeoSampa),
   Voronoi populacional, E2SFCA (setores censitários IBGE 2022), LISA distrital e otimização MCLP.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from src.config import DEFAULT_GEMINI_MODEL, GEMINI_MODELS
from src.data_loader import (
    load_metadata,
    load_municipios,
    load_pni_ubs_vaccines,
    load_pni_vaccines,
    load_sp_geometries,
    load_ubs,
    processed_data_exists,
)
from src.ui.capital_districts import render_capital_districts_page
from src.ui.city_detail import render_city_detail_page
from src.ui.common import PAGES, fmt_int
from src.ui.home import render_home_page
from src.ui.state_panorama import render_state_panorama_page
from src.ui.ubs_search import render_ubs_search_page

st.set_page_config(
    page_title="VacinaSP AI — Inteligência para Vacinação em SP",
    page_icon="💉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .crit-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #FFFFFF;
    }
    .hero-box {
        background: linear-gradient(135deg, #0F766E 0%, #0369A1 100%);
        color: #FFFFFF;
        padding: 28px 32px;
        border-radius: 14px;
        margin-bottom: 1.25rem;
    }
    .hero-box h1 { color: #FFFFFF !important; margin: 0 0 8px 0; font-size: 2.0rem; }
    .hero-box p { color: #E2E8F0; margin: 0; font-size: 1.05rem; line-height: 1.5; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# PONTO DE ENTRADA PRINCIPAL
# =============================================================================
def main() -> None:
    if not processed_data_exists():
        st.error(
            "Os dados processados ainda não foram gerados. "
            "Execute `python scripts/etl/update_data.py` no terminal para baixar os dados oficiais."
        )
        st.stop()

    municipios_df = load_municipios()
    ubs_df = load_ubs()
    vaccines_df = load_pni_vaccines()
    ubs_vaccines_df = load_pni_ubs_vaccines()
    geometries_gdf = load_sp_geometries()
    metadata = load_metadata()

    pni_period = metadata.get("pni", {}).get("period", "out_2026")
    pni_period_label = pni_period.replace("_", "/").upper()

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = PAGES[0]
    if "selected_city_name" not in st.session_state:
        st.session_state["selected_city_name"] = (
            "São Paulo" if "São Paulo" in municipios_df["municipio"].values else municipios_df["municipio"].iloc[0]
        )

    with st.sidebar:
        st.title("💉 VacinaSP AI")
        st.caption("Geoprocessamento, Finanças, Epidemiologia e IA para o SUS em SP")
        st.divider()

        st.radio(
            "Navegação:",
            options=PAGES,
            key="nav_page",
        )

        st.divider()
        city_names = municipios_df["municipio"].tolist()
        selected_city_name = st.selectbox(
            "Município (Análise Detalhada):",
            options=city_names,
            key="selected_city_name",
        )

        st.divider()
        st.subheader("🤖 Google Gemini AI")
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        if env_key:
            st.success("Chave `GEMINI_API_KEY` detectada no ambiente.")
            api_key_input = env_key
        else:
            api_key_input = st.text_input(
                "Google Gemini API Key",
                type="password",
                placeholder="Cole sua chave AIza...",
                help="Obtenha gratuitamente em https://aistudio.google.com/apikey.",
            )

        default_model_idx = GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL) if DEFAULT_GEMINI_MODEL in GEMINI_MODELS else 0
        selected_model = st.selectbox("Modelo Gemini:", options=GEMINI_MODELS, index=default_model_idx)

        st.divider()
        st.caption(
            f"**Bases Oficiais:** IBGE (2022–2026) • GeoSampa (96 distritos) • PNUD (IDHM) • SICONFI (2025) • "
            f"CNES ({fmt_int(len(ubs_df))} UBS) • PNI ({pni_period_label}) • SIVEP/SINAN/RIPSA (15 doenças)"
        )

    current_page = st.session_state["nav_page"]
    if current_page == "🏠 Início & Metodologia":
        n_vacs_total = int(ubs_vaccines_df["vacina"].nunique()) if not ubs_vaccines_df.empty else 0
        render_home_page(municipios_df, ubs_df, pni_period_label, n_vaccines=n_vacs_total)
    elif current_page == "🏛️ Panorama Estadual (SP)":
        render_state_panorama_page(municipios_df, geometries_gdf, pni_period_label)
    elif current_page == "🗺️ Análise Municipal Detalhada":
        render_city_detail_page(
            municipios_df=municipios_df,
            ubs_df=ubs_df,
            vaccines_df=vaccines_df,
            ubs_vaccines_df=ubs_vaccines_df,
            geometries_gdf=geometries_gdf,
            pni_period_label=pni_period_label,
            selected_city_name=selected_city_name,
            api_key_input=api_key_input,
            selected_model=selected_model,
        )
    elif current_page == "🏥 Consulta de UBS":
        render_ubs_search_page(
            municipios_df=municipios_df,
            ubs_df=ubs_df,
            ubs_vaccines_df=ubs_vaccines_df,
            pni_period_label=pni_period_label,
        )
    else:
        render_capital_districts_page(
            ubs_vaccines_df=ubs_vaccines_df,
            pni_period_label=pni_period_label,
        )


if __name__ == "__main__":
    main()
