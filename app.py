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

import html
import os
import sys
import unicodedata
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st
from shapely.geometry import Point
from streamlit_folium import st_folium

from src.config import DEFAULT_GEMINI_MODEL, GEMINI_MODELS
from src.data_loader import (
    capital_data_exists,
    capital_demand_exists,
    capital_voronoi_exists,
    ibge_pyramid_exists,
    load_capital_districts,
    load_capital_demand,
    load_capital_districts_geo,
    load_capital_moran_lisa,
    load_capital_ubs,
    load_capital_voronoi_geo,
    load_ibge_age_pyramid,
    load_mclp_extended_hours_priority,
    load_metadata,
    load_municipios,
    load_pni_hist_municipios,
    load_pni_hist_ubs,
    load_pni_hist_vacinas_for_ubs,
    load_pni_hist_vacinas_mun,
    load_pni_ubs_vaccines,
    load_pni_vaccines,
    load_sp_geometries,
    load_sp_moran_lisa,
    load_ubs,
    pni_history_exists,
    processed_data_exists,
)
from src.geo_analysis import analyze_city_spatial
from src.llm_advisor import (
    PlanoAcaoMunicipal,
    build_city_context_payload,
    build_deterministic_alerts,
    compute_state_medians,
    format_plan_as_markdown,
    generate_gemini_action_plan,
)
from src.llm_faithfulness import audit_plan_faithfulness
from src.location_allocation import attach_district, plan_extended_hours, plan_new_sites
from src.priority_index import BASE_WEIGHTS, POP_TIER_ORDER, ipv_weight_sensitivity
from src.similarity import find_similar_cities
from src.visualizations import (
    create_age_pyramid_chart,
    create_age_vaccination_rate_chart,
    create_ans_sus_comparison_chart,
    create_capital_districts_folium_map,
    create_capital_overload_scatter,
    create_capital_voronoi_folium_map,
    create_capital_zones_chart,
    create_city_age_history_chart,
    create_city_folium_map,
    create_city_history_timeline_chart,
    create_correlation_heatmap,
    create_efficiency_quadrant_chart,
    create_epidemiological_comparison_chart,
    create_ipv_pillars_chart,
    create_ipv_rank_uncertainty_chart,
    create_lisa_cluster_map,
    create_mclp_curve_chart,
    create_mclp_folium_map,
    create_methodology_demo_figure,
    create_moran_scatter_plot,
    create_peer_comparison_chart,
    create_sp_choropleth_map,
    create_ubs_age_history_chart,
    create_ubs_city_benchmark_chart,
    create_ubs_detail_folium_map,
    create_ubs_history_chart,
    create_ubs_vaccines_chart,
    create_ubs_workload_chart,
    create_vaccines_chart,
)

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


def _clean_text(val: object, default: str = "Não informado") -> str:
    """Converte campo textual tratando None/NaN/string vazia sem exibir 'nan'."""
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    return s


@st.cache_data(show_spinner=False)
def cached_ipv_sensitivity(df: pd.DataFrame, n_sim: int, concentration: float) -> dict:
    """Cache da análise de sensibilidade dos pesos do IPV (Monte Carlo) por recorte."""
    return ipv_weight_sensitivity(df, n_sim=n_sim, concentration=concentration, top_k=20)


def render_ipv_sensitivity_section(filtered_df: pd.DataFrame, tier_filter: str) -> None:
    """Expander com a análise de robustez dos pesos do IPV (OECD/JRC, 2008)."""
    with st.expander("🎲 Robustez do ranking: e se os pesos do IPV fossem outros? (Análise de Sensibilidade)"):
        st.caption(
            "Segue o *Handbook on Constructing Composite Indicators* (OECD/JRC, 2008): sorteamos milhares de "
            "combinações de pesos para os 4 pilares — Dirichlet centrada nos pesos originais "
            f"({' / '.join(f'{w * 100:.0f}%' for w in BASE_WEIGHTS)}) — e medimos quanto o ranking muda. "
            "Municípios que permanecem no Top 20 na grande maioria dos cenários são prioridades **robustas**, "
            "independentes da escolha subjetiva dos pesos."
        )
        sc1, sc2 = st.columns(2)
        with sc1:
            n_sim = st.select_slider("Número de simulações", options=[500, 1000, 2000, 5000], value=2000)
        with sc2:
            conc_label = st.select_slider(
                "Intensidade da perturbação dos pesos",
                options=["Pequena", "Moderada", "Grande"],
                value="Moderada",
            )
        concentration = {"Pequena": 60.0, "Moderada": 20.0, "Grande": 6.0}[conc_label]

        if len(filtered_df) < 25:
            st.info("Recorte com poucos municípios — selecione um porte maior para uma análise significativa.")
            return

        sens = cached_ipv_sensitivity(filtered_df, n_sim, concentration)
        res, mun, cen = sens["resumo"], sens["municipios"], sens["cenarios"]

        def br(x: float, d: int = 2) -> str:
            return f"{x:.{d}f}".replace(".", ",")

        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        m1.metric("Spearman médio vs. original", br(res["local_spearman_media"], 3),
                  delta=f"P5 = {br(res['local_spearman_p05'], 3)}", delta_color="off", delta_arrow="off")
        m2.metric("Top 20 mantido (média)", f"{res['local_topk_media_pct']:.0f}%",
                  delta=f"P5 = {res['local_topk_p05_pct']:.0f}%", delta_color="off", delta_arrow="off")
        m3.metric("Prioridades robustas", f"{res['n_top_k_robustos']} de 20",
                  delta="P(Top 20) ≥ 90%", delta_color="off", delta_arrow="off")
        m4.metric("Spearman c/ pesos 100% aleatórios", br(res["unif_spearman_media"]),
                  delta=f"Top 20 mantido: {res['unif_topk_media_pct']:.0f}%", delta_color="off", delta_arrow="off")
        st.caption(
            "Desvio padrão de cada peso nas simulações (Infra / Fluxo / Epi / Sociofisc.): "
            + " / ".join(f"±{br(x, 1)} p.p." for x in res["peso_desvio_pp"])
            + f" — {res['n_municipios']} municípios, {fmt_int(res['n_sim'])} cenários."
        )

        st.plotly_chart(create_ipv_rank_uncertainty_chart(mun), width="stretch")
        st.caption("🟢 P(Top 20) ≥ 90% · 🟠 60–90% · 🔴 < 60%. Barra = intervalo P5–P95 do ranking; traço preto = ranking original.")

        st.markdown("**Cenários determinísticos: pesos iguais e remoção de um pilar por vez (leave-one-out)**")
        st.dataframe(
            cen.rename(
                columns={
                    "cenario": "Cenário",
                    "pesos": "Pesos (Infra / Fluxo / Epi / Sociofisc.)",
                    "spearman_vs_base": "Spearman vs. original",
                    "top20_mantidos_pct": "% do Top 20 mantido",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        worst = cen.iloc[1:].sort_values("spearman_vs_base").iloc[0]
        st.caption(
            f"O pilar mais influente é aquele cuja remoção mais altera o ranking: **{worst['cenario'].replace('Sem ', '')}** "
            f"(Spearman cai para {br(worst['spearman_vs_base'])})."
        )


def render_faithfulness_audit(plan: PlanoAcaoMunicipal, payload: dict) -> None:
    """Auditoria automática: cada número citado pelo Gemini existe nos dados enviados?"""
    rep = audit_plan_faithfulness(plan, payload)
    st.markdown("##### 🔎 Auditoria de Fidelidade Numérica do Plano")
    if rep.n_avaliadas == 0:
        st.info("O plano não cita números verificáveis.")
        return

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Números verificados", f"{rep.n_exato + rep.n_derivado} de {rep.n_avaliadas}",
              delta=f"{fmt_num(rep.fidelidade_pct)}% de fidelidade", delta_color="off", delta_arrow="off")
    a2.metric("Não encontrados nos dados", rep.n_nao_verificado,
              delta="revisar" if rep.n_nao_verificado else "nenhum",
              delta_color="inverse" if rep.n_nao_verificado else "off", delta_arrow="off")
    a3.metric("Ações com base numérica", f"{fmt_num(rep.acoes_fundamentadas_pct, 0)}%",
              delta="justificativa cita dado verificado", delta_color="off", delta_arrow="off")
    a4.metric("Fidelidade ajustada ao acaso", f"{fmt_num(rep.fidelidade_ajustada_pct)}%",
              delta=f"acaso = {fmt_num(rep.taxa_acaso_pct)}%", delta_color="off", delta_arrow="off")

    if rep.n_nao_verificado:
        st.warning(
            f"**{rep.n_nao_verificado} número(s)** citados pelo modelo não foram encontrados no JSON enviado "
            "(nem como cálculo simples entre indicadores equivalentes). Podem ser alucinações — revise antes de usar o plano."
        )
    status_label = {
        "exato": "✅ Exato",
        "derivado": "🧮 Derivado",
        "nao_verificado": "❌ Não encontrado",
        "projecao": "📈 Projeção",
        "ignorado": "➖ Ignorado",
    }
    with st.expander("Ver todas as alegações numéricas e suas fontes no JSON"):
        st.caption(
            "**Exato**: valor presente no JSON (na precisão escrita). **Derivado**: diferença, razão ou variação % entre "
            "o mesmo indicador do município, da mediana SP ou de cidades similares (ou vs. parâmetros do MS). "
            "**Projeção**: meta em *impacto esperado*, fora do escore. **Ignorado**: anos, unidades e contagens ≤ 10. "
            "A *taxa de acaso* repete a verificação com os números perturbados em ±10–50%."
        )
        show = rep.claims.assign(status=rep.claims["status"].map(status_label))
        st.dataframe(
            show[["status", "numero", "campo", "fonte_no_payload", "contexto"]].rename(
                columns={"status": "Status", "numero": "Número", "campo": "Campo do plano",
                         "fonte_no_payload": "Fonte no JSON", "contexto": "Trecho"}
            ),
            width="stretch",
            hide_index=True,
        )


@st.cache_data(show_spinner=False)
def cached_mclp(scenario: str, p: int, radius_m: float, method: str):
    """Resolve o MCLP da Capital (cache por cenário/parâmetros) e devolve resultado + setores descobertos."""
    import geopandas as gpd
    from scipy.spatial import cKDTree

    demand = load_capital_demand()
    ubs = load_capital_ubs()
    ubs_m = gpd.GeoSeries(gpd.points_from_xy(ubs["longitude"], ubs["latitude"]), crs="EPSG:4326").to_crs("EPSG:31983")
    ubs_xy = np.column_stack([ubs_m.x, ubs_m.y])
    if scenario == "novas_salas":
        geo = load_sp_geometries()
        boundary_m = geo[geo["codigo_ibge"] == 3550308].to_crs("EPSG:31983").geometry.union_all()
        res = plan_new_sites(demand, ubs_xy, boundary_m, p=p, radius_m=radius_m, method=method)
        ref_xy = ubs_xy
    else:
        res = plan_extended_hours(demand, ubs, p=p, radius_m=radius_m, method=method)
        ref_xy = ubs_xy[ubs["atende_noite"].astype(bool).to_numpy()]
    res.sites = attach_district(res.sites, load_capital_districts_geo())

    # Setores descobertos (antes da intervenção) para o mapa — os 3.000 mais populosos
    dxy = demand[["x_m", "y_m"]].to_numpy()
    if len(ref_xy) > 0:
        dist, _ = cKDTree(ref_xy).query(dxy)
        unc = demand[dist > radius_m].nlargest(3000, "pop_sus_2026")
    else:
        unc = demand.nlargest(3000, "pop_sus_2026")
    pts = gpd.GeoSeries(gpd.points_from_xy(unc["x_m"], unc["y_m"]), crs="EPSG:31983").to_crs("EPSG:4326")
    unc = unc.assign(latitude=pts.y.to_numpy(), longitude=pts.x.to_numpy())
    return res, unc


def render_mclp_tab() -> None:
    """Aba de otimização de localização (Maximal Covering Location Problem) da Capital."""
    st.markdown(
        "**Onde agir para alcançar mais gente?** O *Maximal Covering Location Problem* (Church & ReVelle, 1974) "
        "escolhe os **p** locais que cobrem o maior número de moradores **SUS-dependentes** que hoje estão "
        "longe de qualquer posto. A demanda são os **26.889 setores censitários habitados** (IBGE 2022, pop. 2026 "
        "× fração SUS-dependente da ANS); a solução **exata** é obtida por programação inteira (HiGHS)."
    )
    c1, c2, c3, c4 = st.columns([1.5, 1.0, 1.0, 1.0])
    with c1:
        scen_label = st.radio(
            "Cenário",
            ["🏥 Abrir novas salas de vacina", "🌙 Estender horário de UBS existentes"],
            key="mclp_scenario",
        )
    scenario = "novas_salas" if scen_label.startswith("🏥") else "turno_estendido"
    with c2:
        p = st.slider("Número de locais (p)", 1, 30, 10, key="mclp_p")
    with c3:
        radius_km = st.select_slider(
            "Raio de cobertura",
            options=[0.8, 1.0, 1.5, 2.0],
            value=1.0 if scenario == "novas_salas" else 1.5,
            format_func=lambda v: f"{v:.1f} km".replace(".", ","),
            key=f"mclp_r_{scenario}",
        )
    with c4:
        method = st.radio("Solução", ["exato", "guloso"], format_func=str.capitalize, key="mclp_method")

    with st.spinner("Otimizando localização..."):
        res, unc = cached_mclp(scenario, p, radius_km * 1000.0, method)

    alvo = "novas salas" if scenario == "novas_salas" else "UBS com turno estendido"
    m1, m2 = st.columns(2)
    m3, m4 = st.columns(2)
    m1.metric("Cobertura atual", f"{fmt_num(res.pct_antes)}%",
              delta=f"{fmt_int(res.demanda_total - res.coberta_antes)} descobertos", delta_color="off", delta_arrow="off")
    m2.metric(f"Com {res.p} {alvo}", f"{fmt_num(res.pct_depois)}%",
              delta=f"+{fmt_num(res.pct_depois - res.pct_antes)} p.p.", delta_color="normal")
    m3.metric("Moradores SUS alcançados", f"+{fmt_int(res.ganho)}",
              delta=f"{fmt_int(res.ganho / max(len(res.sites), 1))} por local", delta_color="off", delta_arrow="off")
    if res.gap_guloso_pct is not None:
        m4.metric("Heurística gulosa vs. ótimo", f"−{fmt_num(res.gap_guloso_pct, 2)}%",
                  delta=f"resolvido em {fmt_num(res.tempo_s)} s", delta_color="off", delta_arrow="off")
    else:
        m4.metric("Tempo de solução", f"{fmt_num(res.tempo_s)} s", delta="heurística gulosa", delta_color="off", delta_arrow="off")

    st_folium(
        create_mclp_folium_map(res.sites, load_capital_ubs(), load_capital_districts_geo(), res.raio_m, unc, scenario),
        height=560,
        width=None,
        returned_objects=[],
        key=f"mclp_map_{scenario}_{p}_{radius_km}_{method}",
    )
    st.caption(
        "🔴 Locais recomendados (número = ordem de prioridade) com o raio de cobertura · "
        "🟠 setores SUS-dependentes hoje descobertos (3.000 mais populosos) · "
        "🔵 UBS com turno noturno/24h · ⚪ demais UBS."
    )

    g1, g2 = st.columns([1.0, 1.15], gap="large")
    with g1:
        st.plotly_chart(create_mclp_curve_chart(res.curva, res.coberta_antes, res.demanda_total, res.p), width="stretch")
    with g2:
        cols = ["ordem"] + (["nome_fantasia"] if scenario == "turno_estendido" else []) + ["distrito", "ganho_pop", "ganho_acumulado"]
        st.dataframe(
            res.sites[[c for c in cols if c in res.sites.columns]].rename(
                columns={"ordem": "#", "nome_fantasia": "UBS", "distrito": "Distrito",
                         "ganho_pop": "Moradores alcançados", "ganho_acumulado": "Acumulado"}
            ),
            width="stretch",
            hide_index=True,
            height=340,
        )
    st.caption(
        "Distância em linha reta (coerente com o E2SFCA); a fração SUS-dependente da ANS é municipal, aplicada "
        "igualmente a todos os setores — áreas de renda alta podem ter demanda SUS superestimada."
    )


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


def _normalize_text(val: object) -> str:
    """Normaliza texto para busca insensível a acentos e maiúsculas/minúsculas."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    text = unicodedata.normalize("NFKD", str(val))
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower().strip()


def _format_cep(val: object) -> str:
    if val is None or pd.isna(val):
        return "Não informado"
    digits = "".join(ch for ch in str(val) if ch.isdigit()).zfill(8)
    if len(digits) == 8 and digits != "00000000":
        return f"{digits[:5]}-{digits[5:]}"
    return str(val) or "Não informado"


@st.cache_data(show_spinner=False)
def build_ubs_search_catalog(ubs_df: pd.DataFrame, municipios_df: pd.DataFrame) -> pd.DataFrame:
    """Enriquece o cadastro CNES das UBS de SP com dados municipais, distritais (Capital) e índices de busca."""
    df = ubs_df.copy()
    df["codigo_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    doses_src = df["doses_aplicadas_mes"] if "doses_aplicadas_mes" in df.columns else pd.Series(0, index=df.index)
    df["doses_aplicadas_mes"] = pd.to_numeric(doses_src, errors="coerce").fillna(0).astype(int)

    mun_cols = [
        c
        for c in [
            "codigo_ibge_6",
            "codigo_ibge",
            "municipio",
            "regiao_imediata",
            "porte_populacional",
            "populacao_estimada_2026",
            "ipv_score",
            "ipv_faixa",
            "ipv_ranking_sp",
            "hab_por_ubs",
            "doses_por_1000_hab",
            "doses_aplicadas_mes",
        ]
        if c in municipios_df.columns
    ]
    mun_sub = municipios_df[mun_cols].rename(columns={"doses_aplicadas_mes": "doses_municipio_mes"})
    df = df.merge(mun_sub, on="codigo_ibge_6", how="left")

    if capital_data_exists():
        cap = load_capital_ubs()[["codigo_cnes", "distrito", "subprefeitura", "zona"]].copy()
        cap["codigo_cnes"] = cap["codigo_cnes"].astype(str).str.zfill(7)
        cap = cap.drop_duplicates(subset=["codigo_cnes"])
        df = df.merge(cap, on="codigo_cnes", how="left")
    else:
        df["distrito"] = np.nan
        df["subprefeitura"] = np.nan
        df["zona"] = np.nan

    df["rank_sp"] = df["doses_aplicadas_mes"].rank(method="min", ascending=False).astype(int)
    df["rank_mun"] = df.groupby("codigo_ibge_6")["doses_aplicadas_mes"].rank(method="min", ascending=False).astype(int)
    df["total_ubs_mun"] = df.groupby("codigo_ibge_6")["codigo_cnes"].transform("count").astype(int)

    df["_name_norm"] = df["nome_fantasia"].map(_normalize_text)
    doses_fmt = df["doses_aplicadas_mes"].map(fmt_int)
    df["_select_label"] = (
        df["nome_fantasia"].fillna("").astype(str)
        + " — "
        + df["municipio"].fillna("Não informado").astype(str)
        + " (CNES "
        + df["codigo_cnes"]
        + " • "
        + doses_fmt
        + " doses)"
    )
    search_parts = (
        df["nome_fantasia"].fillna("").astype(str)
        + " "
        + df["codigo_cnes"].fillna("").astype(str)
        + " "
        + df["municipio"].fillna("").astype(str)
        + " "
        + df["bairro"].fillna("").astype(str)
        + " "
        + df["logradouro"].fillna("").astype(str)
        + " "
        + df["cep"].fillna("").astype(str)
        + " "
        + df["distrito"].fillna("").astype(str)
        + " "
        + df["subprefeitura"].fillna("").astype(str)
        + " "
        + df["zona"].fillna("").astype(str)
    )
    df["_search_blob"] = search_parts.map(_normalize_text)
    return df


def _compute_nearby_ubs(
    catalog_df: pd.DataFrame,
    sel_row: pd.Series,
    top_n: int = 10,
) -> tuple[pd.DataFrame, float | None, int, int]:
    """Calcula a distância Haversine (em km) até todas as outras UBS de SP e retorna as mais próximas."""
    sel_cnes = str(sel_row["codigo_cnes"]).zfill(7)
    if pd.isna(sel_row.get("latitude")) or pd.isna(sel_row.get("longitude")):
        return catalog_df.iloc[0:0].copy(), None, 0, 0
    lat1 = np.radians(float(sel_row["latitude"]))
    lon1 = np.radians(float(sel_row["longitude"]))

    others = catalog_df[
        (catalog_df["codigo_cnes"] != sel_cnes)
        & catalog_df["latitude"].notna()
        & catalog_df["longitude"].notna()
    ].copy()
    if others.empty:
        return others, None, 0, 0

    lat2 = np.radians(others["latitude"].to_numpy(dtype=float))
    lon2 = np.radians(others["longitude"].to_numpy(dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    dist_km = 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    others["distancia_km"] = dist_km
    nearest_dist = float(np.nanmin(dist_km)) if len(dist_km) > 0 else None
    within_2km = int(np.sum(dist_km <= 2.0))
    within_5km = int(np.sum(dist_km <= 5.0))
    nearby = others.nsmallest(top_n, "distancia_km").reset_index(drop=True)
    return nearby, nearest_dist, within_2km, within_5km


# =============================================================================
# PÁGINA 1: INÍCIO & METODOLOGIA (EXPLICAÇÃO VISUAL + GUIAS PARA OS MAPAS)
# =============================================================================
def render_home_page(
    municipios_df: pd.DataFrame,
    ubs_df: pd.DataFrame,
    pni_period_label: str,
    n_vaccines: int = 90,
) -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>💉 VacinaSP AI — Inteligência Territorial para Vacinação</h1>
            <p>
                Plataforma aberta de análise geoespacial, fiscal, epidemiológica e IA generativa para apoiar
                gestores públicos a identificar gargalos, priorizar investimentos e aumentar o fluxo de
                vacinação nos <b>645 municípios do Estado de São Paulo</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPIs gerais do estado
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Municípios Analisados", fmt_int(len(municipios_df)), delta="100% do Estado de SP", delta_color="off")
    with c2:
        st.metric("População Est. 2026", f"{municipios_df['populacao_estimada_2026'].sum()/1e6:.1f} mi", delta="IBGE 2026", delta_color="off")
    with c3:
        st.metric("UBS / Postos SUS", fmt_int(len(ubs_df)), delta=f"{fmt_int(ubs_df['atende_noite'].sum())} turno noturno/24h", delta_color="off")
    with c4:
        st.metric(
            f"Doses PNI ({pni_period_label})",
            f"{municipios_df['doses_aplicadas_mes'].sum()/1e6:.2f} mi",
            delta=f"{fmt_int(n_vaccines)} tipos de vacina",
            delta_color="off",
        )
    with c5:
        n_crit = int((municipios_df["ipv_faixa"] == "Crítica").sum())
        st.metric("Municípios em Prioridade Crítica", fmt_int(n_crit), delta="IPV ≥ 70 / 100", delta_color="off")

    st.write("")

    # CTAs principais logo acima da metodologia para quem já quiser ir direto aos mapas
    cta1, cta2, cta3 = st.columns(3, gap="medium")
    with cta1:
        st.button(
            "🏛️ Panorama Estadual (Mapa SP + IPV)",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("🏛️ Panorama Estadual (SP)",),
        )
    with cta2:
        st.button(
            "🗺️ Análise Municipal (Voronoi & Gemini AI)",
            width="stretch",
            on_click=navigate_to,
            args=("🗺️ Análise Municipal Detalhada",),
        )
    with cta3:
        st.button(
            "🏥 Pesquisar UBS (Raio-X por Posto)",
            width="stretch",
            on_click=navigate_to,
            args=("🏥 Consulta de UBS",),
        )

    st.divider()

    # Seção didática: Voronoi e Fecho Convexo
    st.header("🧭 Como funcionam os conceitos geoespaciais do sistema?")
    st.write(
        "Antes de explorar os mapas, entenda em 1 minuto o que significam as duas principais ferramentas "
        "de geometria computacional usadas aqui para medir se as UBS de uma cidade estão bem distribuídas:"
    )

    st.plotly_chart(create_methodology_demo_figure(), width="stretch")

    m1, m2 = st.columns(2, gap="large")
    with m1:
        with st.container(border=True):
            st.subheader("📐 Diagrama de Voronoi (Área de Influência)")
            st.markdown(
                """
                - **O que é?** Divide o território do município em polígonos ("células"), um para cada UBS.
                  Qualquer ponto dentro de uma célula está **mais próximo daquela UBS** do que de qualquer outra.
                - **Para que serve na vacinação?** Permite enxergar rapidamente **vazios assistenciais**:
                  células muito grandes (destacadas em **vermelho** no mapa) indicam regiões onde o cidadão
                  precisa percorrer grandes distâncias até um posto de vacinação.
                - **Como interpretar o CV (Coeficiente de Variação)?** Quanto maior o CV das áreas de Voronoi,
                  mais **desigual** é a distribuição espacial das UBS no município.
                - **Cálculo real em km²:** Todas as geometrias são projetadas para o sistema métrico oficial
                  do Brasil (**SIRGAS 2000 / UTM 23S**) e recortadas exatamente ao limite do município.
                """
            )
    with m2:
        with st.container(border=True):
            st.subheader("🔷 Fecho Convexo / Convex Hull (Alcance Territorial)")
            st.markdown(
                """
                - **O que é?** Imagine esticar um elástico ao redor de todas as UBS da cidade — a figura
                  formada por esse elástico é o **Fecho Convexo**.
                - **Para que serve na vacinação?** Mede o **alcance geográfico da rede de postos**.
                  Se o Fecho Convexo cobre apenas **5% ou 10%** da área de um município extenso, isso revela
                  que quase todas as UBS estão concentradas no centro urbano, deixando bairros afastados e
                  zonas rurais fora do raio principal.
                - **Decisão prática:** Baixa cobertura do Fecho Convexo + distância máxima alta (em km) é o
                  sinal clássico para priorizar **Unidades Móveis de Vacinação**, busca ativa rural ou abertura
                  de novos postos descentralizados.
                """
            )

    st.write("")
    st.header("🎯 Como funciona o Índice de Prioridade Vacinal (IPV — 0 a 100)")
    st.write(
        "Para responder **quais municípios paulistas precisam de investimento com maior urgência**, o sistema "
        "calcula um índice composto de 0 a 100 baseado em 4 pilares ponderados — sempre comparando indicadores "
        "sensíveis ao tamanho da cidade dentro da **mesma faixa populacional** (evitando distorções como comparar "
        "o piso do FPM de microcidades de 1.000 hab. com metrópoles de 1 milhão de hab.):"
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        with st.container(border=True):
            st.markdown("### 🏥 25%")
            st.markdown("**Infraestrutura & Acesso**")
            st.caption("Hab./UBS (ajustado ao porte), carência de turno noturno/24h e UBS sem vacinação ativa.")
    with p2:
        with st.container(border=True):
            st.markdown("### 💉 30%")
            st.markdown("**Fluxo Vacinal & Evasão**")
            st.caption("Ritmo de doses/1.000 hab. (PNI) e evasão de moradores se vacinando em cidades vizinhas.")
    with p3:
        with st.container(border=True):
            st.markdown("### 🦠 25%")
            st.markdown("**Risco Epidemiológico**")
            st.caption("Incidência de SRAG (Influenza, COVID, VSR), Dengue, Tuberculose, Hepatite B, Meningites e Febre Amarela.")
    with p4:
        with st.container(border=True):
            st.markdown("### 💰 20%")
            st.markdown("**Contexto Sociofiscal**")
            st.caption("Investimento em Saúde per capita (SICONFI, ajustado ao porte), IDHM e Alfabetização (Censo 2022).")

    st.write("")
    with st.expander("🤖 E qual o papel do Benchmark (kNN) e do Google Gemini AI?"):
        st.markdown(
            """
            1. **Benchmark Multidimensional (`scikit-learn` kNN)**: em vez de comparar cidades aleatórias,
               o algoritmo encontra os **5 municípios mais parecidos** com a cidade analisada em população,
               densidade, área, PIB per capita, IDHM, alfabetização e investimento em Saúde e Educação.
            2. **Vacinas por Posto (CNES × PNI)**: cada UBS no mapa exibe o volume exato de doses aplicadas
               e o mix de imunobiológicos no período, revelando postos sobrecarregados vs. ociosos.
            3. **Google Gemini AI (Saída Estruturada)**: recebe todos os 63 indicadores reais em JSON e
               gera um **Plano de Ação Municipal priorizado** (curto, médio e longo prazo) distinguindo
               problemas de orçamento, gestão operacional, distribuição territorial e risco epidemiológico.
            """
        )

    st.divider()
    b1, b2, b3 = st.columns(3)
    with b1:
        st.button(
            "🏛️ Abrir Mapa do Estado de SP (645 cidades)",
            type="primary",
            width="stretch",
            key="cta_bottom_state",
            on_click=navigate_to,
            args=("🏛️ Panorama Estadual (SP)",),
        )
    with b2:
        st.button(
            "🔎 Ver caso crítico: Guarulhos (IPV 70,8)",
            width="stretch",
            key="cta_guarulhos",
            on_click=navigate_to,
            args=("🗺️ Análise Municipal Detalhada", "Guarulhos"),
        )
    with b3:
        st.button(
            "🏙️ Explorar Capital SP (96 Distritos & 492 UBS)",
            width="stretch",
            key="cta_sp",
            on_click=navigate_to,
            args=("🏙️ Capital SP (96 Distritos)",),
        )


# =============================================================================
# PÁGINA 2: PANORAMA ESTADUAL (SP — 645 MUNICÍPIOS + IPV + CORRELAÇÕES)
# =============================================================================
def render_state_panorama_page(
    municipios_df: pd.DataFrame,
    geometries_gdf,
    pni_period_label: str,
) -> None:
    st.title("🏛️ Panorama Estadual — São Paulo (645 Municípios)")
    st.caption(
        f"Visão macro de prioridade de investimento (IPV), ritmo vacinal ({pni_period_label}), "
        "infraestrutura SUS (CNES), investimento público (SICONFI) e doenças imunopreveníveis."
    )

    # Filtros no topo
    fc1, fc2 = st.columns([1.4, 1.0])
    with fc1:
        metric_options = {
            "🎯 Índice de Prioridade Vacinal (IPV 0–100)": ("ipv_score", "IPV (0–100)", "YlOrRd", False),
            "💉 Ritmo Vacinal (Doses / 1.000 hab.)": ("doses_por_1000_hab", "Doses / 1.000 hab.", "YlGnBu", False),
            "👶 Ritmo Infantil 0–4 anos (Doses / 1.000 crianças)": ("doses_0_4_por_1000_criancas", "Doses 0–4a / 1k crianças", "YlGnBu", False),
            "👴 Ritmo Idosos 60+ anos (Doses / 1.000 idosos)": ("doses_60_mais_por_1000_idosos", "Doses 60+ / 1k idosos", "YlGnBu", False),
            "🏥 Pressão por Posto — Bruta (Habitantes / UBS)": ("hab_por_ubs", "Habitantes / UBS", "OrRd", False),
            "🛡️ Pressão Real SUS — Hab. SUS-dep. / UBS (ANS)": ("hab_sus_por_ubs", "Hab. SUS-dep. / UBS (ANS)", "OrRd", False),
            "🏦 Cobertura de Planos Privados — ANS (%)": ("cobertura_privada_ans_pct", "Cobertura Privada ANS (%)", "PuBu", False),
            "👥 % População Idosa 60+ (IBGE Censo 2022)": ("pct_pop_60_mais", "% Pop. 60+ anos", "Purples", False),
            "⏳ Índice de Envelhecimento (IBGE Censo 2022)": ("indice_envelhecimento", "Idosos / 100 jovens 0–14", "RdPu", False),
            "💰 Investimento em Saúde per capita (R$)": ("investimento_saude_per_capita", "Saúde / hab. (R$)", "Viridis", False),
            "📚 Investimento em Educação per capita (R$)": ("investimento_educacao_per_capita", "Educação / hab. (R$)", "Blues", False),
            "🦠 Incidência SRAG 2026 (/ 100k hab.)": ("srag_por_100k_hab", "SRAG / 100k hab.", "Reds", False),
            "🦟 Incidência Dengue 2026 (/ 100k hab.)": ("dengue_por_100k_hab", "Dengue / 100k hab.", "Oranges", False),
            "📈 IDHM (Censo 2010)": ("idhm_2010", "IDHM", "Tealgrn", False),
        }
        metric_options = {k: v for k, v in metric_options.items() if v[0] in municipios_df.columns}
        chosen_metric_key = st.selectbox("Indicador para o Mapa e Rankings:", list(metric_options.keys()))
        m_col, m_label, m_scale, m_rev = metric_options[chosen_metric_key]

    with fc2:
        tier_filter = st.selectbox(
            "Filtrar rankings por porte populacional:",
            options=["Todos os 645 municípios", *POP_TIER_ORDER],
        )

    filtered_df = (
        municipios_df
        if tier_filter == "Todos os 645 municípios"
        else municipios_df[municipios_df["porte_populacional"] == tier_filter].copy()
    )

    # Mapa Coroplético de todo o Estado de SP
    fig_sp_map = create_sp_choropleth_map(
        df=municipios_df,
        geometries_gdf=geometries_gdf,
        metric_col=m_col,
        metric_label=m_label,
        color_scale=m_scale,
        reverse_scale=m_rev,
    )
    st.plotly_chart(fig_sp_map, width="stretch")

    # Achados-chave automáticos do estudo
    st.subheader("💡 Achados Estruturais do Estudo Estadual")
    over12k = municipios_df[municipios_df["hab_por_ubs"] > 12_000]
    pct_over12k_big = (
        (over12k["populacao_estimada_2026"] >= 100_000).mean() * 100.0 if len(over12k) > 0 else 0.0
    )
    top_saude_city = municipios_df.nlargest(1, "investimento_saude_per_capita").iloc[0]
    top_saude_big = municipios_df[municipios_df["populacao_estimada_2026"] >= 50_000].nlargest(
        1, "investimento_saude_per_capita"
    ).iloc[0]
    top_evasion = municipios_df.nsmallest(1, "saldo_fluxo_doses").iloc[0]
    fa_muns = int(
        (
            (municipios_df["febre_amarela_humanos_24_26"] > 0)
            | (municipios_df["febre_amarela_epizootias_24_26"] > 0)
        ).sum()
    )

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.info(
            f"**Efeito Metrópole (>100k hab.)**\n\n"
            f"**{pct_over12k_big:.0f}%** das {len(over12k)} cidades acima de 12 mil hab./UBS têm mais de 100 mil habitantes "
            "— justificando a normalização do IPV por porte e o zoom por bairros na Capital."
        )
    with a2:
        st.info(
            f"**Efeito Piso do FPM vs. Polos**\n\n"
            f"No geral, **{top_saude_city['municipio']}** lidera Saúde/hab. ({fmt_brl(top_saude_city['investimento_saude_per_capita'])}, "
            f"{fmt_int(top_saude_city['populacao_estimada_2026'])} hab.). Acima de 50k hab., lidera **{top_saude_big['municipio']}** ({fmt_brl(top_saude_big['investimento_saude_per_capita'])})."
        )
    with a3:
        st.warning(
            f"**Maior Evasão de Fluxo Vacinal**\n\n"
            f"**{top_evasion['municipio']}** teve saldo de **{fmt_int(top_evasion['saldo_fluxo_doses'])} doses** no mês "
            f"({fmt_int(top_evasion['doses_aplicadas_mes'])} locais vs. {fmt_int(top_evasion['doses_residentes_mes'])} residentes vacinados)."
        )
    with a4:
        st.error(
            f"**Alerta Febre Amarela (2024–2026)**\n\n"
            f"**{fa_muns} municípios** paulistas registraram casos humanos ({int(municipios_df['febre_amarela_humanos_24_26'].sum())}) "
            f"ou epizootias em primatas ({int(municipios_df['febre_amarela_epizootias_24_26'].sum())})."
        )

    st.divider()

    # Top 20 Prioridade de Investimento (IPV) no porte selecionado
    st.subheader(f"🎯 Top 20 Municípios Prioritários para Investimento — {tier_filter}")
    st.caption(
        "Ordenados pelo **Índice de Prioridade Vacinal (IPV 0–100)**. Selecione qualquer município abaixo para abrir o mapa Voronoi e o consultor Gemini."
    )

    top20 = filtered_df.nlargest(20, "ipv_score").copy()
    cols_ipv = [
        "ipv_ranking_sp",
        "municipio",
        "porte_populacional",
        "populacao_estimada_2026",
        "ipv_score",
        "ipv_faixa",
        "principal_gargalo",
        "score_infraestrutura",
        "score_fluxo_vacinal",
        "score_epidemiologico",
        "score_sociofiscal",
        "doses_por_1000_hab",
        "hab_por_ubs",
        "investimento_saude_per_capita",
    ]
    rename_ipv = {
        "ipv_ranking_sp": "# SP",
        "municipio": "Município",
        "porte_populacional": "Porte",
        "populacao_estimada_2026": "Pop. 2026",
        "ipv_score": "IPV (0–100)",
        "ipv_faixa": "Prioridade",
        "principal_gargalo": "Principal Gargalo",
        "score_infraestrutura": "Infra.",
        "score_fluxo_vacinal": "Fluxo",
        "score_epidemiologico": "Epi.",
        "score_sociofiscal": "Sociofisc.",
        "doses_por_1000_hab": "Doses/1k",
        "hab_por_ubs": "Hab./UBS",
        "investimento_saude_per_capita": "Saúde/hab (R$)",
    }
    st.dataframe(top20[cols_ipv].rename(columns=rename_ipv), width="stretch", hide_index=True)

    # Atalho direto para abrir uma cidade do Top 20 na Análise Municipal
    jc1, jc2 = st.columns([2.2, 1.0])
    with jc1:
        quick_city = st.selectbox(
            "Inspecionar um município do Top 20 no mapa detalhado (Voronoi, UBS & Gemini):",
            options=top20["municipio"].tolist(),
        )
    with jc2:
        st.write("")
        st.write("")
        st.button(
            "🗺️ Abrir Análise Municipal",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("🗺️ Análise Municipal Detalhada", quick_city),
        )

    render_ipv_sensitivity_section(filtered_df, tier_filter)

    st.divider()

    # Top 10 vs Bottom 10 no indicador escolhido + Matriz de Correlação
    st.subheader(f"📊 Extremos no Indicador Selecionado ({m_label}) — {tier_filter}")
    valid_m = filtered_df.dropna(subset=[m_col])
    ext_cols = list(dict.fromkeys(["municipio", "populacao_estimada_2026", "total_ubs_cnes", m_col, "ipv_score"]))
    ext_rename = {
        "municipio": "Município",
        "populacao_estimada_2026": "Pop. 2026",
        "total_ubs_cnes": "UBS",
        "ipv_score": "IPV (0–100)",
        m_col: m_label,
    }
    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown(f"**Top 10 Maiores — {m_label}**")
        t10 = valid_m.nlargest(10, m_col)[ext_cols].rename(columns=ext_rename)
        st.dataframe(t10, width="stretch", hide_index=True)
    with r2:
        st.markdown(f"**Top 10 Menores — {m_label}**")
        b10 = valid_m.nsmallest(10, m_col)[ext_cols].rename(columns=ext_rename)
        st.dataframe(b10, width="stretch", hide_index=True)

    st.divider()
    st.subheader("🔬 Matriz de Correlações Estatísticas (Spearman)")
    st.caption(
        "Correlação de Spearman (robusta a outliers como Borá) sobre todos os municípios do recorte selecionado."
    )
    st.plotly_chart(create_correlation_heatmap(filtered_df), width="stretch")

    # Ajuste ANS — População Exclusivamente SUS-Dependente
    if "hab_sus_por_ubs" in municipios_df.columns and "cobertura_privada_ans_pct" in municipios_df.columns:
        st.divider()
        st.subheader("🛡️ População Exclusivamente SUS-Dependente (Ajuste ANS — Set/2026)")
        st.caption(
            "Filtra exclusivamente beneficiários de planos **Médico-Hospitalares** (Dados Abertos ANS) para separar "
            "sobrecarga aparente em cidades ricas (alta saúde suplementar) da sobrecarga real sobre o SUS."
        )
        pop_tot_sp = max(float(municipios_df["populacao_estimada_2026"].sum()), 1.0)
        benef_tot_sp = float(municipios_df["beneficiarios_ans_med"].sum())
        sus_tot_sp = float(municipios_df["populacao_sus_dependente"].sum())
        n_over_bruto = int((municipios_df["hab_por_ubs"] > 12_000).sum())
        n_over_sus = int((municipios_df["hab_sus_por_ubs"] > 12_000).sum())

        ac1, ac2, ac3, ac4 = st.columns(4)
        with ac1:
            st.metric("Beneficiários ANS (SP)", f"{benef_tot_sp/1e6:.2f} mi", delta=f"{benef_tot_sp/pop_tot_sp*100:.1f}% da pop. SP", delta_color="off")
        with ac2:
            st.metric("Pop. Exclusivamente SUS", f"{sus_tot_sp/1e6:.2f} mi", delta=f"{sus_tot_sp/pop_tot_sp*100:.1f}% sem plano médico", delta_color="off")
        with ac3:
            st.metric("Cidades > 12k hab./UBS (Bruto)", fmt_int(n_over_bruto), delta="População total / UBS", delta_color="off")
        with ac4:
            st.metric("Cidades > 12k SUS-dep./UBS", fmt_int(n_over_sus), delta=f"{n_over_sus - n_over_bruto} após ajuste ANS", delta_color="inverse")

        st.plotly_chart(create_ans_sus_comparison_chart(municipios_df, top_n=15), width="stretch")

    # Autocorrelação Espacial Formal (Moran's I Global + LISA Local)
    st.divider()
    st.subheader("🧭 Autocorrelação Espacial Formal (Moran's I Global & Clusters LISA)")
    st.caption(
        "Estatística espacial em SIRGAS 2000 (EPSG:31983) com matriz de vizinhança Queen padronizada por linha "
        "(Ilhabela conectada ao vizinho mais próximo), 999 permutações condicionais (Anselin, 1995) e opção de ajuste FDR."
    )
    lc1, lc2 = st.columns([2.0, 1.0])
    with lc1:
        lisa_metric_map = {
            "🏥 Pressão Bruta (Hab. / UBS)": ("hab_por_ubs", "Habitantes / UBS"),
            "🛡️ Pressão Real SUS (Hab. SUS-dep. / UBS)": ("hab_sus_por_ubs", "Hab. SUS-dep. / UBS"),
            "🎯 Índice de Prioridade Vacinal (IPV 0–100)": ("ipv_score", "IPV (0–100)"),
            "💉 Ritmo Vacinal (Doses / 1.000 hab.)": ("doses_por_1000_hab", "Doses / 1.000 hab."),
            "🦠 Incidência SRAG 2026 (/ 100k hab.)": ("srag_por_100k_hab", "SRAG / 100k hab."),
            "🦟 Incidência Dengue 2026 (/ 100k hab.)": ("dengue_por_100k_hab", "Dengue / 100k hab."),
        }
        lisa_metric_map = {k: v for k, v in lisa_metric_map.items() if v[0] in municipios_df.columns}
        sel_lisa_key = st.selectbox("Variável para Análise LISA (645 municípios):", list(lisa_metric_map.keys()), key="sp_lisa_metric")
        l_col, l_label = lisa_metric_map[sel_lisa_key]
    with lc2:
        st.write("")
        use_fdr_sp = st.checkbox("Aplicar ajuste Benjamini-Hochberg (FDR)", value=False, key="sp_lisa_fdr")

    sp_merged_lisa, sp_lisa_res = load_sp_moran_lisa(l_col, permutations=999)
    counts_active = sp_lisa_res.cluster_counts_fdr if use_fdr_sp else sp_lisa_res.cluster_counts

    lm1, lm2, lm3, lm4, lm5 = st.columns(5)
    with lm1:
        st.metric("Moran's I Global", f"{sp_lisa_res.moran_i:+.4f}", delta=f"E[I] = {sp_lisa_res.expected_i:.4f}", delta_color="off")
    with lm2:
        st.metric("z-score (999 perm.)", f"{sp_lisa_res.z_score:+.2f}", delta=f"p = {sp_lisa_res.p_value_perm:.4f}", delta_color="off")
    with lm3:
        st.metric("Hotspots (Alto-Alto)", fmt_int(counts_active.get("Alto-Alto (Hotspot)", 0)), delta="Cluster crítico", delta_color="off")
    with lm4:
        st.metric("Coldspots (Baixo-Baixo)", fmt_int(counts_active.get("Baixo-Baixo (Coldspot)", 0)), delta="Cluster baixo", delta_color="off")
    with lm5:
        n_outliers = counts_active.get("Alto-Baixo (Outlier Alto)", 0) + counts_active.get("Baixo-Alto (Outlier Baixo)", 0)
        st.metric("Outliers Espaciais", fmt_int(n_outliers), delta=f"Média {sp_lisa_res.mean_neighbors:.1f} vizinhos", delta_color="off")

    st.info(sp_lisa_res.interpretation_pt())

    lmap_c, lscat_c = st.columns([1.2, 1.0], gap="medium")
    with lmap_c:
        st.plotly_chart(
            create_lisa_cluster_map(
                gdf=sp_merged_lisa,
                lisa_df=sp_lisa_res.results_df,
                id_col="codigo_ibge",
                name_col="municipio",
                metric_col=l_col,
                metric_label=l_label,
                title=f"Mapa de Clusters LISA (SP — 645 Municípios) — {l_label}",
                use_fdr=use_fdr_sp,
                simplify_tol=0.004,
            ),
            width="stretch",
        )
    with lscat_c:
        st.plotly_chart(
            create_moran_scatter_plot(
                gdf=sp_merged_lisa,
                lisa_df=sp_lisa_res.results_df,
                name_col="municipio",
                metric_label=l_label,
                moran_i=sp_lisa_res.moran_i,
                z_score=sp_lisa_res.z_score,
                p_val=sp_lisa_res.p_value_perm,
                use_fdr=use_fdr_sp,
            ),
            width="stretch",
        )

    c_col_name = "lisa_cluster_fdr" if use_fdr_sp else "lisa_cluster"
    p_col_name = "p_fdr" if use_fdr_sp else "p_sim"
    hh_mask = sp_lisa_res.results_df[c_col_name] == "Alto-Alto (Hotspot)"
    if hh_mask.any():
        with st.expander(f"🔴 Ver municípios em Hotspots Alto-Alto ({int(hh_mask.sum())} municípios)"):
            hh_tbl = sp_merged_lisa.loc[hh_mask, ["municipio", "porte_populacional", "populacao_estimada_2026", l_col, "ipv_score"]].copy()
            hh_tbl["local_i"] = sp_lisa_res.results_df.loc[hh_mask, "local_i"].values
            hh_tbl["p_val"] = sp_lisa_res.results_df.loc[hh_mask, p_col_name].values
            st.dataframe(
                hh_tbl.sort_values(l_col, ascending=False).rename(
                    columns={
                        "municipio": "Município",
                        "porte_populacional": "Porte",
                        "populacao_estimada_2026": "Pop. 2026",
                        l_col: l_label,
                        "ipv_score": "IPV (0–100)",
                        "local_i": "Moran Local (Iᵢ)",
                        "p_val": "p-valor",
                    }
                ),
                width="stretch",
                hide_index=True,
            )


# =============================================================================
# PÁGINA 3: ANÁLISE MUNICIPAL DETALHADA (VORONOI, POSTOS, SICONFI, 15 VPDs, GEMINI)
# =============================================================================
def render_city_detail_page(
    municipios_df: pd.DataFrame,
    ubs_df: pd.DataFrame,
    vaccines_df: pd.DataFrame,
    ubs_vaccines_df: pd.DataFrame,
    geometries_gdf,
    pni_period_label: str,
    selected_city_name: str,
    api_key_input: str,
    selected_model: str,
) -> None:
    city_row = municipios_df[municipios_df["municipio"] == selected_city_name].iloc[0]
    codigo_ibge = int(city_row["codigo_ibge"])
    codigo_ibge_6 = int(city_row["codigo_ibge_6"])

    city_geom = geometries_gdf[geometries_gdf["codigo_ibge"] == codigo_ibge]
    city_ubs = ubs_df[ubs_df["codigo_ibge_6"] == codigo_ibge_6].copy()
    city_vaccines = vaccines_df[vaccines_df["codigo_ibge_6"] == codigo_ibge_6].copy()
    city_ubs_vac = ubs_vaccines_df[ubs_vaccines_df["codigo_ibge_6"] == codigo_ibge_6].copy()

    spatial = analyze_city_spatial(
        city_gdf_wgs84=city_geom,
        city_ubs_df=city_ubs,
        population=float(city_row["populacao_estimada_2026"]),
    )
    peers_df = find_similar_cities(municipios_df, codigo_ibge=codigo_ibge, top_k=5)

    state_medians = compute_state_medians(municipios_df)

    # Cabeçalho + Badge de IPV
    faixa = str(city_row.get("ipv_faixa", "Moderada"))
    faixa_color = {"Crítica": "#DC2626", "Alta": "#EA580C", "Moderada": "#D97706", "Controlada": "#059669"}.get(faixa, "#334155")

    st.title(f"🗺️ {selected_city_name} — Diagnóstico Municipal")
    st.markdown(
        f"Código IBGE: **{codigo_ibge}** | Porte: **{html.escape(str(city_row.get('porte_populacional', '')))}** | "
        f"Região Imediata: **{html.escape(str(city_row.get('regiao_imediata', '')))}** &nbsp;&nbsp;"
        f"<span class='crit-badge' style='background:{faixa_color};'>IPV {city_row['ipv_score']:.1f}/100 ({html.escape(faixa)} • #{int(city_row['ipv_ranking_sp'])}/645)</span>",
        unsafe_allow_html=True,
    )

    st.write("")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric(
            "População Est. 2026",
            fmt_int(city_row["populacao_estimada_2026"]),
            delta=f"Censo 2022: {fmt_int(city_row['populacao_censo_2022'])}",
            delta_color="off",
        )
    with k2:
        st.metric(
            "UBS / Postos SUS",
            fmt_int(spatial.ubs_total_cnes),
            delta=f"{spatial.ubs_night_shift_count} turno noturno/24h",
            delta_color="normal" if spatial.ubs_night_shift_count > 0 else "off",
        )
    with k3:
        hab_sus_val = city_row.get("hab_sus_por_ubs")
        ans_cov_val = city_row.get("cobertura_privada_ans_pct")
        k3_delta = (
            f"SUS-dep: {fmt_int(hab_sus_val)} ({ans_cov_val:.0f}% ANS)"
            if pd.notna(hab_sus_val) and pd.notna(ans_cov_val)
            else f"Mediana SP: {fmt_int(state_medians['hab_por_ubs'])}"
        )
        st.metric(
            "Habitantes / UBS",
            fmt_int(spatial.hab_per_ubs) if spatial.hab_per_ubs else "—",
            delta=k3_delta,
            delta_color="off",
        )
    with k4:
        diff_rate = float(city_row["doses_por_1000_hab"]) - state_medians["doses_por_1000_hab"]
        st.metric(
            f"Ritmo PNI ({pni_period_label})",
            f"{fmt_num(city_row['doses_por_1000_hab'], 1)} / 1k",
            delta=f"{diff_rate:+.1f} vs. mediana SP",
        )
    with k5:
        saude_pc = city_row.get("investimento_saude_per_capita")
        ano_sic = city_row.get("ano_siconfi")
        st.metric(
            f"Saúde per capita ({int(ano_sic) if pd.notna(ano_sic) else 'SICONFI'})",
            fmt_brl(saude_pc),
            delta=f"IDHM: {fmt_num(city_row.get('idhm_2010'), 3)}",
            delta_color="off",
        )

    st.write("")

    tab_geo, tab_pyr, tab_hist, tab_fiscal, tab_epi, tab_bench, tab_ai = st.tabs(
        [
            "🗺️ Mapa, Voronoi & Postos (UBS)",
            "👥 Pirâmide Etária (IBGE)",
            "📈 Histórico (2020–2026)",
            "💰 Investimento & Socioeconômico",
            "🦠 Vigilância (15 Doenças)",
            "📊 Benchmark (Cidades Similares)",
            "🤖 Plano de Ação (Gemini AI)",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: MAPA INTERATIVO, VORONOI, CONVEX HULL & VACINAS POR POSTO (UBS)
    # -------------------------------------------------------------------------
    with tab_geo:
        col_map, col_stats = st.columns([2.2, 1.0], gap="large")
        with col_map:
            st.subheader("Cobertura Territorial das UBS (Voronoi & Fecho Convexo)")
            folium_map = create_city_folium_map(selected_city_name, spatial)
            st_folium(folium_map, width=None, height=520, returned_objects=[], key=f"city_map_{codigo_ibge}")
            st.caption(
                "🟢 Verde: UBS com turno noturno/24h | 🔵 Azul: UBS diurna | "
                "Clique em qualquer UBS para ver doses e principais vacinas. Polígonos vermelhos = maiores células de Voronoi (vazios assistenciais)."
            )

        with col_stats:
            st.subheader("Métricas Espaciais (SIRGAS 2000)")
            st.metric("Área Territorial", f"{fmt_num(spatial.city_area_km2, 1)} km²")
            st.metric(
                "Cobertura do Fecho Convexo",
                f"{fmt_num(spatial.convex_hull_coverage_pct, 1)}%"
                if spatial.convex_hull_coverage_pct is not None
                else "N/A (< 3 UBS)",
                delta=f"{fmt_num(spatial.convex_hull_area_km2, 1)} km²"
                if spatial.convex_hull_area_km2 is not None
                else None,
                delta_color="off",
            )
            st.metric(
                "Distância Máxima até UBS",
                f"{fmt_num(spatial.max_territory_dist_to_ubs_km, 1)} km"
                if spatial.max_territory_dist_to_ubs_km is not None
                else "—",
            )
            st.metric(
                "Área Média / Máx. Voronoi",
                f"{fmt_num(spatial.voronoi_mean_area_km2, 1)} km²"
                if spatial.voronoi_mean_area_km2 is not None
                else "N/A (< 4 UBS)",
                delta=f"Máx: {fmt_num(spatial.voronoi_max_area_km2, 1)} km² | CV: {fmt_num(spatial.voronoi_cv, 2)}"
                if spatial.voronoi_max_area_km2 is not None
                else None,
                delta_color="off",
            )
            st.metric(
                "Distância Média entre UBS Vizinhas",
                f"{fmt_num(spatial.avg_nearest_ubs_dist_km, 2)} km"
                if spatial.avg_nearest_ubs_dist_km is not None
                else "—",
            )

            for note in spatial.notes:
                st.info(note)

        st.divider()
        st.subheader(f"💉 Vacinas Aplicadas por Posto / UBS em {selected_city_name} ({pni_period_label})")

        if not city_ubs.empty and "doses_aplicadas_mes" in city_ubs.columns:
            col_u1, col_u2 = st.columns([1.15, 1.0], gap="large")
            with col_u1:
                fig_workload = create_ubs_workload_chart(city_ubs, selected_city_name, top_n=15)
                st.plotly_chart(fig_workload, width="stretch")

            with col_u2:
                ubs_sorted = city_ubs.sort_values("doses_aplicadas_mes", ascending=False).reset_index(drop=True)
                ubs_options = [
                    f"{r['nome_fantasia']} (CNES {r['codigo_cnes']} — {fmt_int(r['doses_aplicadas_mes'])} doses)"
                    for _, r in ubs_sorted.iterrows()
                ]
                sel_ubs_label = st.selectbox(
                    "Inspecione as vacinas aplicadas em uma UBS específica:",
                    options=ubs_options,
                    key=f"sel_ubs_{codigo_ibge}",
                )
                sel_idx = ubs_options.index(sel_ubs_label)
                sel_ubs_row = ubs_sorted.iloc[sel_idx]
                sel_cnes = str(sel_ubs_row["codigo_cnes"]).zfill(7)

                this_ubs_vacs = city_ubs_vac[city_ubs_vac["codigo_cnes"].str.zfill(7) == sel_cnes]
                if not this_ubs_vacs.empty:
                    fig_ubs_v = create_ubs_vaccines_chart(this_ubs_vacs, str(sel_ubs_row["nome_fantasia"]))
                    st.plotly_chart(fig_ubs_v, width="stretch")
                else:
                    st.info(
                        f"A unidade **{sel_ubs_row['nome_fantasia']}** não registrou doses no PNI em {pni_period_label}."
                    )
                st.button(
                    f"🏥 Ver ficha completa de {str(sel_ubs_row['nome_fantasia'])[:38]}",
                    width="stretch",
                    key=f"jump_ubs_{codigo_ibge}_{sel_cnes}",
                    on_click=navigate_to,
                    args=("🏥 Consulta de UBS", selected_city_name, sel_cnes),
                )

        with st.expander(f"📋 Lista completa de UBS / Postos SUS em {selected_city_name} ({len(city_ubs)} unidades)"):
            if not city_ubs.empty:
                cols_ubs = [
                    c
                    for c in [
                        "codigo_cnes",
                        "nome_fantasia",
                        "tipo_unidade",
                        "bairro",
                        "doses_aplicadas_mes",
                        "top_vacinas_resumo",
                        "turno_atendimento",
                        "atende_noite",
                    ]
                    if c in city_ubs.columns
                ]
                display_ubs = (
                    city_ubs.sort_values("doses_aplicadas_mes", ascending=False)[cols_ubs]
                    if "doses_aplicadas_mes" in city_ubs.columns
                    else city_ubs[cols_ubs]
                ).rename(
                    columns={
                        "codigo_cnes": "CNES",
                        "nome_fantasia": "Unidade",
                        "tipo_unidade": "Tipo",
                        "bairro": "Bairro",
                        "doses_aplicadas_mes": f"Doses ({pni_period_label})",
                        "top_vacinas_resumo": "Principais Vacinas no Posto",
                        "turno_atendimento": "Turno",
                        "atende_noite": "Noturno/24h",
                    }
                )
                st.dataframe(display_ubs, width="stretch", hide_index=True)
            else:
                st.warning("Nenhuma UBS encontrada no CNES para este município.")

    # -------------------------------------------------------------------------
    # TAB 2: FINANÇAS PÚBLICAS (SICONFI) & SOCIOECONÔMICO
    # -------------------------------------------------------------------------
    with tab_fiscal:
        st.subheader("Eficiência Fiscal e Perfil Socioeconômico")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.metric(
                "Investimento em Saúde / hab.",
                fmt_brl(city_row.get("investimento_saude_per_capita")),
                delta=f"{fmt_num(city_row.get('pct_orcamento_saude'), 1)}% do orçamento"
                if pd.notna(city_row.get("pct_orcamento_saude"))
                else None,
                delta_color="off",
            )
        with f2:
            st.metric(
                "Atenção Básica (10.301) / hab.",
                fmt_brl(city_row.get("investimento_atencao_basica_per_capita")),
                delta="Subfunção primária SUS",
                delta_color="off",
            )
        with f3:
            st.metric(
                "Investimento em Educação / hab.",
                fmt_brl(city_row.get("investimento_educacao_per_capita")),
                delta=f"{fmt_num(city_row.get('pct_orcamento_educacao'), 1)}% do orçamento"
                if pd.notna(city_row.get("pct_orcamento_educacao"))
                else None,
                delta_color="off",
            )
        with f4:
            st.metric(
                "Alfabetização (Censo 2022)",
                fmt_num(city_row.get("taxa_alfabetizacao_2022"), 2, "%"),
                delta=f"IDHM (2010): {fmt_num(city_row.get('idhm_2010'), 3)} | PIB/hab: {fmt_brl(city_row.get('pib_per_capita_2023'))}",
                delta_color="off",
            )

        if "investimento_saude_per_capita" in municipios_df.columns and municipios_df["investimento_saude_per_capita"].notna().any():
            peer_ibges = peers_df["codigo_ibge"].astype(int).tolist() if not peers_df.empty else []
            fig_eff = create_efficiency_quadrant_chart(municipios_df, codigo_ibge, peer_ibges)
            st.plotly_chart(fig_eff, width="stretch")
            st.caption(
                "Quadrante superior esquerdo: **Alta eficiência relativa** (ritmo acima da mediana com menor gasto per capita). "
                "Quadrante inferior direito: **Oportunidade de ganho operacional** (investimento acima da mediana, porém ritmo abaixo)."
            )

    # -------------------------------------------------------------------------
    # TAB 3: VIGILÂNCIA EPIDEMIOLÓGICA (15 DOENÇAS IMUNOPREVENÍVEIS)
    # -------------------------------------------------------------------------
    with tab_epi:
        st.subheader("Notificações de Doenças Imunopreveníveis (SIVEP-Gripe, SINAN e RIPSA)")
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            st.metric(
                "SRAG 2026 (Total)",
                fmt_int(city_row.get("srag_total_2026", 0)),
                delta=f"{fmt_num(city_row.get('srag_por_100k_hab', 0), 1)} / 100k hab.",
                delta_color="off",
            )
        with e2:
            st.metric(
                "SRAG Influenza / COVID / VSR",
                f"{fmt_int(city_row.get('srag_influenza_2026', 0))} / {fmt_int(city_row.get('srag_covid_2026', 0))} / {fmt_int(city_row.get('srag_vsr_2026', 0))}",
                delta=f"Óbitos SRAG: {fmt_int(city_row.get('srag_obitos_2026', 0))}",
                delta_color="off",
            )
        with e3:
            st.metric(
                "Dengue 2026 (SINAN)",
                fmt_int(city_row.get("dengue_casos_2026", 0)),
                delta=f"{fmt_num(city_row.get('dengue_por_100k_hab', 0), 1)} / 100k hab.",
                delta_color="off",
            )
        with e4:
            st.metric(
                "Febre Amarela (2024–2026)",
                f"{fmt_int(city_row.get('febre_amarela_humanos_24_26', 0))} hum.",
                delta=f"{fmt_int(city_row.get('febre_amarela_epizootias_24_26', 0))} epizootias (primatas)",
                delta_color="off",
            )
        with e5:
            st.metric(
                "Meningocócica (RIPSA 2025)",
                fmt_int(city_row.get("meningococica_casos_2025", 0)),
                delta=f"Não meningo.: {fmt_int(city_row.get('meningite_nao_meningo_casos_2025', 0))} casos",
                delta_color="off",
            )

        e5_col, e6_col = st.columns(2)
        with e5_col:
            st.metric(
                "Tuberculose (BCG — RIPSA 2024)",
                f"{fmt_num(city_row.get('tuberculose_taxa_100k_2024', 0), 1)} / 100k",
                delta="Taxa de incidência anual",
                delta_color="off",
            )
        with e6_col:
            st.metric(
                "Hepatite B (RIPSA 2024)",
                f"{fmt_num(city_row.get('hepatite_b_taxa_100k_2024', 0), 1)} / 100k",
                delta=f"Sarampo: {fmt_int(city_row.get('sarampo_casos_2025', 0))} | Difteria: {fmt_int(city_row.get('difteria_casos_2025', 0))} | Tétano: {fmt_int(city_row.get('tetano_acidental_casos_2025', 0))}",
                delta_color="off",
            )

        st.markdown(f"#### Painel Completo: Doenças Imunopreveníveis × Doses Aplicadas no Município ({pni_period_label})")

        def _sum_vacs(matcher) -> int:
            if city_ubs_vac.empty:
                return 0
            raw_names = city_ubs_vac["vacina"].astype(str).str.strip()
            mask = raw_names.apply(matcher)
            return int(city_ubs_vac.loc[mask, "doses"].sum())

        def _not_dil_or_ig(u: str) -> bool:
            return not u.startswith(("DIL", "IG"))

        vpd_rows = [
            {"Doença Imunoprevenível": "Influenza (SRAG)", "Notificações / Incidência": f"{fmt_int(city_row.get('srag_influenza_2026', 0))} casos (2026)", "Fonte": "SIVEP-Gripe 2026", "Vacina(s) PNI": "INF3 / INF4 / Influenza", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper().startswith("INF"))},
            {"Doença Imunoprevenível": "COVID-19 (SRAG)", "Notificações / Incidência": f"{fmt_int(city_row.get('srag_covid_2026', 0))} casos (2026)", "Fonte": "SIVEP-Gripe 2026", "Vacina(s) PNI": "COVID-19", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper().startswith("COV"))},
            {"Doença Imunoprevenível": "VSR (SRAG)", "Notificações / Incidência": f"{fmt_int(city_row.get('srag_vsr_2026', 0))} casos (2026)", "Fonte": "SIVEP-Gripe 2026", "Vacina(s) PNI": "VVSR-Rec / Nirsevimabe", "Doses no mês (PNI)": _sum_vacs(lambda r: any(k in r.upper() for k in ("VSR", "RSV", "NIRSEVIMABE")))},
            {"Doença Imunoprevenível": "Dengue", "Notificações / Incidência": f"{fmt_int(city_row.get('dengue_casos_2026', 0))} casos ({fmt_num(city_row.get('dengue_por_100k_hab', 0), 1)}/100k)", "Fonte": "SINAN 2026", "Vacina(s) PNI": "DNG (Qdenga)", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper() == "DNG" or "DENG" in r.upper())},
            {"Doença Imunoprevenível": "Febre Amarela", "Notificações / Incidência": f"{fmt_int(city_row.get('febre_amarela_humanos_24_26', 0))} hum. / {fmt_int(city_row.get('febre_amarela_epizootias_24_26', 0))} epizootias", "Fonte": "MS (2024–2026)", "Vacina(s) PNI": "VFA", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper().startswith("VFA"))},
            {"Doença Imunoprevenível": "Doença Meningocócica", "Notificações / Incidência": f"{fmt_int(city_row.get('meningococica_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.13", "Vacina(s) PNI": "MenACWY / MenC / MenB", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper().startswith("MEN"))},
            {"Doença Imunoprevenível": "Meningite não meningocócica", "Notificações / Incidência": f"{fmt_int(city_row.get('meningite_nao_meningo_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.14", "Vacina(s) PNI": "VPC20 / VPC10 / VPP23 / Penta / Hexa / Hib", "Doses no mês (PNI)": _sum_vacs(lambda r: _not_dil_or_ig(r.upper()) and (r.upper().startswith(("VPC", "VPP", "HIB", "PENTA", "HEXA")) or "PNM" in r.upper()))},
            {"Doença Imunoprevenível": "Tuberculose", "Notificações / Incidência": f"{fmt_num(city_row.get('tuberculose_taxa_100k_2024', 0), 2)} / 100k hab. (2024)", "Fonte": "RIPSA MRB.2.05", "Vacina(s) PNI": "BCG", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper().startswith("BCG"))},
            {"Doença Imunoprevenível": "Hepatite B", "Notificações / Incidência": f"{fmt_num(city_row.get('hepatite_b_taxa_100k_2024', 0), 2)} / 100k hab. (2024)", "Fonte": "RIPSA MRB.2.03", "Vacina(s) PNI": "HB / Penta / Hexa / HA-HB", "Doses no mês (PNI)": _sum_vacs(lambda r: _not_dil_or_ig(r.upper()) and (r.upper() in {"HB", "PENTA"} or r.upper().startswith("HEXA") or "HEPB" in r.upper() or "-HB" in r.upper()))},
            {"Doença Imunoprevenível": "Sarampo", "Notificações / Incidência": f"{fmt_int(city_row.get('sarampo_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.01", "Vacina(s) PNI": "SCR / SCRV / SR / Sarampo", "Doses no mês (PNI)": _sum_vacs(lambda r: _not_dil_or_ig(r.upper()) and (r.upper() in {"SCR", "SCRV", "SCRV-2", "SR", "SARAMPO", "TETRA"} or r.upper().startswith(("SCR", "SARAMPO", "TETRA"))))},
            {"Doença Imunoprevenível": "Rubéola", "Notificações / Incidência": f"{fmt_int(city_row.get('rubeola_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.02", "Vacina(s) PNI": "SCR / SCRV / SR / Tetra Viral", "Doses no mês (PNI)": _sum_vacs(lambda r: _not_dil_or_ig(r.upper()) and (r.upper() in {"SCR", "SCRV", "SCRV-2", "SR", "TETRA"} or r.upper().startswith(("SCR", "TETRA"))))},
            {"Doença Imunoprevenível": "Difteria", "Notificações / Incidência": f"{fmt_int(city_row.get('difteria_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.04", "Vacina(s) PNI": "dT / dTpa / DTP / Penta / Hexa", "Doses no mês (PNI)": _sum_vacs(lambda r: _not_dil_or_ig(r.upper()) and r.upper().startswith(("DT", "PENTA", "HEXA")))},
            {"Doença Imunoprevenível": "Tétano Acidental", "Notificações / Incidência": f"{fmt_int(city_row.get('tetano_acidental_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.07", "Vacina(s) PNI": "dT / dTpa / DTP / Penta / Hexa", "Doses no mês (PNI)": _sum_vacs(lambda r: _not_dil_or_ig(r.upper()) and r.upper().startswith(("DT", "PENTA", "HEXA")))},
            {"Doença Imunoprevenível": "Tétano Neonatal", "Notificações / Incidência": f"{fmt_int(city_row.get('tetano_neonatal_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.06", "Vacina(s) PNI": "dTpa / dT", "Doses no mês (PNI)": _sum_vacs(lambda r: r in {"dT", "dTpa", "dTpa/VIP"})},
            {"Doença Imunoprevenível": "Raiva Humana", "Notificações / Incidência": f"{fmt_int(city_row.get('raiva_humana_casos_2025', 0))} casos (2025)", "Fonte": "RIPSA MRB.1.09", "Vacina(s) PNI": "VR / VR-EG / Vero", "Doses no mês (PNI)": _sum_vacs(lambda r: r.upper() in {"VR", "VR-2", "VR-EG"} or "RAIVA" in r.upper() or "VERO" in r.upper())},
        ]
        st.dataframe(pd.DataFrame(vpd_rows), width="stretch", hide_index=True)

        c_epi1, c_epi2 = st.columns(2)
        with c_epi1:
            fig_srag = create_epidemiological_comparison_chart(
                city_row,
                peers_df,
                metric_col="srag_por_100k_hab",
                title="Incidência de SRAG 2026 vs. Cidades Similares",
                yaxis_label="Casos de SRAG / 100 mil hab.",
                bar_color="#DC2626",
            )
            st.plotly_chart(fig_srag, width="stretch")
        with c_epi2:
            fig_deng = create_epidemiological_comparison_chart(
                city_row,
                peers_df,
                metric_col="dengue_por_100k_hab",
                title="Incidência de Dengue 2026 vs. Cidades Similares",
                yaxis_label="Casos prováveis / 100 mil hab.",
                bar_color="#EA580C",
            )
            st.plotly_chart(fig_deng, width="stretch")

    # -------------------------------------------------------------------------
    # TAB 4: BENCHMARK ENTRE CIDADES SIMILARES & MIX VACINAL (PNI)
    # -------------------------------------------------------------------------
    with tab_bench:
        st.subheader("Comparação com os 5 Municípios Mais Similares de SP (kNN Multidimensional)")
        st.caption(
            "Similaridade calculada via `scikit-learn` (StandardScaler + NearestNeighbors) sobre população, "
            "densidade demográfica, área, PIB per capita, IDHM, alfabetização e investimento em Saúde e Educação."
        )

        col_b1, col_b2 = st.columns([1.25, 1.0])
        with col_b1:
            fig_peers = create_peer_comparison_chart(city_row, peers_df, state_medians["doses_por_1000_hab"])
            st.plotly_chart(fig_peers, width="stretch")
        with col_b2:
            if not city_vaccines.empty:
                fig_vac = create_vaccines_chart(city_vaccines, selected_city_name)
                st.plotly_chart(fig_vac, width="stretch")
            else:
                st.info("Sem registros detalhados de imunobiológicos no período para este município.")

        saldo = int(city_row["saldo_fluxo_doses"])
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Doses Aplicadas no Município", fmt_int(city_row["doses_aplicadas_mes"]))
        with m2:
            st.metric("Doses Recebidas por Residentes", fmt_int(city_row["doses_residentes_mes"]))
        with m3:
            st.metric(
                "Saldo de Fluxo (Local − Residentes)",
                f"{saldo:+,}".replace(",", "."),
                delta="Polo atrator" if saldo > 0 else ("Evasão p/ vizinhos" if saldo < 0 else "Equilibrado"),
                delta_color="off",
            )
        with m4:
            st.metric(
                "Ranking Estadual de Fluxo",
                f"#{int(city_row['ranking_sp_fluxo'])} / 645",
                delta=f"{fmt_num(city_row['pct_doses_rotina'], 1)}% rotina PNI",
                delta_color="off",
            )

        st.markdown("#### Tabela Comparativa de Pares Similares")
        if not peers_df.empty:
            cols_table = [
                c
                for c in [
                    "municipio",
                    "similaridade_pct",
                    "ipv_score",
                    "populacao_estimada_2026",
                    "idhm_2010",
                    "investimento_saude_per_capita",
                    "total_ubs_cnes",
                    "ubs_turno_noturno",
                    "hab_por_ubs",
                    "doses_por_1000_hab",
                ]
                if c in peers_df.columns
            ]
            rename_map = {
                "municipio": "Município",
                "similaridade_pct": "Similaridade (%)",
                "ipv_score": "IPV",
                "populacao_estimada_2026": "Pop. Est. 2026",
                "idhm_2010": "IDHM",
                "investimento_saude_per_capita": "Saúde/hab (R$)",
                "total_ubs_cnes": "UBS",
                "ubs_turno_noturno": "UBS Noturnas",
                "hab_por_ubs": "Hab./UBS",
                "doses_por_1000_hab": "Doses/1k hab.",
            }
            st.dataframe(peers_df[cols_table].rename(columns=rename_map), width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 5: DIAGNÓSTICO (IPV + ALERTAS) & PLANO DE AÇÃO COM GOOGLE GEMINI
    # -------------------------------------------------------------------------
    with tab_ai:
        st.subheader(f"Diagnóstico e Plano de Ação — {selected_city_name}")

        col_ipv_chart, col_alerts = st.columns([1.05, 1.15], gap="large")
        with col_ipv_chart:
            st.plotly_chart(create_ipv_pillars_chart(city_row), width="stretch")
            st.caption(
                f"Principal gargalo identificado pelo IPV: **{city_row.get('principal_gargalo', '')}** "
                f"(posição **#{int(city_row['ipv_ranking_sp'])}** de 645 em urgência estadual)."
            )
        with col_alerts:
            st.markdown("#### Sinais Objetivos Detectados nos Dados")
            alerts = build_deterministic_alerts(city_row, spatial, state_medians)
            for level, msg in alerts:
                if level == "error":
                    st.error(msg)
                elif level == "warning":
                    st.warning(msg)
                elif level == "success":
                    st.success(msg)
                else:
                    st.info(msg)

        st.divider()
        st.markdown("#### Consultor Estratégico com Google Gemini AI (Saída Estruturada)")
        st.write(
            "O modelo analisa em conjunto o IPV (0–100), demografia (IBGE), IDHM, alfabetização, investimento em "
            "Saúde e Educação (SICONFI), geoprocessamento (Voronoi / Convex Hull / carga por UBS), 15 doenças "
            "imunopreveníveis e benchmark com as 5 cidades mais similares."
        )

        payload = build_city_context_payload(
            city_row=city_row,
            spatial=spatial,
            peers_df=peers_df,
            top_vaccines_df=city_vaccines,
            state_medians=state_medians,
            pni_period_label=pni_period_label,
        )

        with st.expander("🔍 Inspecionar dados estruturados (JSON) enviados ao Gemini"):
            st.json(payload)

        cache_key = f"gemini_plan_{codigo_ibge}_{selected_model}"
        col_btn1, col_btn2 = st.columns([1.2, 2.8])
        with col_btn1:
            run_gemini = st.button(
                "✨ Gerar Plano de Ação com Gemini",
                type="primary",
                width="stretch",
                disabled=not bool(api_key_input),
            )
        if not api_key_input:
            with col_btn2:
                st.info("Informe sua `GEMINI_API_KEY` na barra lateral (ou no `.env`) para gerar o plano com IA.")

        if run_gemini:
            with st.spinner(f"Consultando {selected_model} com os indicadores de {selected_city_name}..."):
                try:
                    plan = generate_gemini_action_plan(
                        payload=payload,
                        api_key=api_key_input,
                        model_name=selected_model,
                    )
                    st.session_state[cache_key] = plan
                except Exception as exc:
                    st.error(f"Erro ao consultar a API do Gemini: {exc}")

        plan: PlanoAcaoMunicipal | None = st.session_state.get(cache_key)
        if plan is not None:
            badge_colors = {
                "Baixo": "#059669",
                "Moderado": "#D97706",
                "Alto": "#EA580C",
                "Crítico": "#DC2626",
            }
            bg = badge_colors.get(plan.nivel_criticidade, "#334155")
            st.markdown(
                f"**Nível de Criticidade (Gemini):** "
                f"<span class='crit-badge' style='background:{bg};'>{plan.nivel_criticidade}</span>",
                unsafe_allow_html=True,
            )

            st.markdown("##### Resumo Executivo")
            st.write(plan.resumo_executivo)

            c_pf, c_ga = st.columns(2)
            with c_pf:
                st.markdown("##### ✅ Pontos Fortes")
                for p in plan.pontos_fortes:
                    st.markdown(f"- {p}")
            with c_ga:
                st.markdown("##### ⚠️ Gargalos Identificados")
                for g in plan.gargalos_identificados:
                    st.markdown(f"- {g}")

            st.markdown("##### 🎯 Plano de Ação Priorizado")
            for idx, acao in enumerate(plan.plano_de_acao, 1):
                prio_icon = {"Alta": "🔴", "Média": "🟡", "Baixa": "🟢"}.get(acao.prioridade, "⚪")
                with st.container(border=True):
                    st.markdown(
                        f"**{idx}. {acao.titulo}** &nbsp; `{prio_icon} Prioridade {acao.prioridade}` &nbsp; `{acao.horizonte}`"
                    )
                    st.write(acao.descricao)
                    st.caption(f"📊 **Fundamento nos dados:** {acao.justificativa_dados}")
                    st.caption(f"📈 **Impacto esperado:** {acao.impacto_esperado}")

            st.markdown("##### 🏆 Insights do Benchmark")
            st.info(plan.insights_benchmark)

            render_faithfulness_audit(plan, payload)

            md_report = format_plan_as_markdown(selected_city_name, plan, payload)
            st.download_button(
                label="📥 Baixar Plano de Ação (.md)",
                data=md_report,
                file_name=f"plano_vacinacao_{selected_city_name.lower().replace(' ', '_')}.md",
                mime="text/markdown",
            )

    # -------------------------------------------------------------------------
    # TAB 6: HISTÓRICO PARTICIONADO (2020–2026 — ANO/MÊS)
    # -------------------------------------------------------------------------
    with tab_hist:
        st.subheader(f"📈 Série Histórica Particionada (2020–2026) — {selected_city_name}")
        if not pni_history_exists():
            st.info(
                "Nenhuma partição histórica (ano/mês) encontrada ainda. "
                "Execute `python scripts/build_pni_history.py` para gerar o histórico particionado 2020–2026."
            )
        else:
            hist_mun_all = load_pni_hist_municipios()
            hist_ubs_all = load_pni_hist_ubs()
            hist_vac_mun_all = load_pni_hist_vacinas_mun()

            hist_mun = hist_mun_all[hist_mun_all["codigo_ibge_6"] == codigo_ibge_6].sort_values(["ano", "mes"])
            n_parts = len(hist_mun)
            st.caption(
                f"**{n_parts} partição(ões) ano/mês** carregada(s) em Parquet (`data/processed/pni_historico/`). "
                "O painel atualiza automaticamente conforme novas partições são gravadas."
            )

            if hist_mun.empty:
                st.warning("Sem registros históricos PNI para este município nas partições disponíveis.")
            else:
                latest = hist_mun.iloc[-1]
                pct_sus = (latest["doses_sus"] / max(latest["doses_total"], 1)) * 100.0
                pct_fds = (latest["doses_fim_de_semana"] / max(latest["doses_total"], 1)) * 100.0

                h1, h2, h3, h4, h5 = st.columns(5)
                with h1:
                    st.metric("Participação SUS", f"{pct_sus:.1f}%", delta=f"Privado: {100-pct_sus:.1f}%", delta_color="off")
                with h2:
                    st.metric("Doses em Fim de Semana", f"{pct_fds:.1f}%", delta=f"{fmt_int(latest['doses_fim_de_semana'])} doses sáb/dom", delta_color="off")
                with h3:
                    st.metric("Gestantes / Puérperas", fmt_int(latest["doses_gestante_puerpera"]), delta=f"Ref. {int(latest['ano'])}/{int(latest['mes']):02d}", delta_color="off")
                with h4:
                    st.metric("Atraso Médio RNDS", f"{fmt_num(latest['atraso_medio_rnds_dias'], 1)} dias", delta="dt_entrada − dt_vacina", delta_color="off")
                with h5:
                    st.metric("D1 / D2-D3 / Reforço", f"{fmt_int(latest['doses_d1'])} / {fmt_int(latest['doses_d2_d3'])} / {fmt_int(latest['doses_reforco'])}", delta=f"Única: {fmt_int(latest['doses_unica'])}", delta_color="off")

                hc1, hc2 = st.columns(2, gap="large")
                with hc1:
                    st.plotly_chart(create_city_history_timeline_chart(hist_mun, selected_city_name), width="stretch")
                with hc2:
                    st.plotly_chart(create_city_age_history_chart(hist_mun, selected_city_name), width="stretch")

                # Evolução por Posto / UBS individual
                st.divider()
                st.markdown("#### 🏥 Evolução Histórica por Posto / UBS (2020–2026)")
                hist_ubs_city = hist_ubs_all[hist_ubs_all["codigo_ibge_6"] == codigo_ibge_6].copy()
                if not hist_ubs_city.empty and not city_ubs.empty:
                    ubs_name_map = (
                        city_ubs.assign(_cnes=city_ubs["codigo_cnes"].astype(str).str.zfill(7))
                        .set_index("_cnes")["nome_fantasia"]
                        .to_dict()
                    )
                    ubs_totals = (
                        hist_ubs_city.groupby("codigo_cnes", as_index=False)["doses_total"]
                        .sum()
                        .sort_values("doses_total", ascending=False)
                    )
                    ubs_totals["label"] = ubs_totals.apply(
                        lambda r: f"{ubs_name_map.get(r['codigo_cnes'], 'Estabelecimento CNES ' + r['codigo_cnes'])} ({r['codigo_cnes']} — {fmt_int(r['doses_total'])} doses)",
                        axis=1,
                    )
                    sel_hist_ubs = st.selectbox(
                        "Escolha um posto/UBS para ver a curva histórica:",
                        options=ubs_totals["label"].tolist(),
                        key=f"hist_ubs_sel_{codigo_ibge}",
                    )
                    sel_hist_cnes = ubs_totals.loc[ubs_totals["label"] == sel_hist_ubs, "codigo_cnes"].iloc[0]
                    sel_hist_name = ubs_name_map.get(sel_hist_cnes, f"CNES {sel_hist_cnes}")
                    sub_ubs_hist = hist_ubs_city[hist_ubs_city["codigo_cnes"] == sel_hist_cnes]
                    st.plotly_chart(create_ubs_history_chart(sub_ubs_hist, sel_hist_name), width="stretch")

                # Evolução de uma vacina específica no município
                hist_vac_city = hist_vac_mun_all[hist_vac_mun_all["codigo_ibge_6"] == codigo_ibge_6].copy()
                if not hist_vac_city.empty:
                    top_v_list = (
                        hist_vac_city.groupby("vacina")["doses"].sum().sort_values(ascending=False).index.tolist()
                    )
                    sel_v_hist = st.selectbox(
                        "Acompanhe a evolução de uma vacina específica no município:",
                        options=top_v_list,
                        key=f"hist_vac_sel_{codigo_ibge}",
                    )
                    sub_v = hist_vac_city[hist_vac_city["vacina"] == sel_v_hist].sort_values(["ano", "mes"]).copy()
                    sub_v["periodo"] = sub_v["ano"].astype(str) + "-" + sub_v["mes"].astype(int).astype(str).str.zfill(2)
                    import plotly.graph_objects as go

                    fig_vh = go.Figure(
                        data=[
                            go.Bar(
                                x=sub_v["periodo"],
                                y=sub_v["doses"],
                                marker_color="#0284C7",
                                text=[f"{int(v):,}" for v in sub_v["doses"]],
                                textposition="outside",
                            )
                        ]
                    )
                    fig_vh.update_layout(
                        title=f"Evolução da Vacina {sel_v_hist} em {selected_city_name}",
                        xaxis_title="Competência (Ano-Mês)",
                        yaxis_title="Doses aplicadas",
                        template="plotly_white",
                        height=330,
                        margin=dict(t=50, b=35, l=40, r=20),
                    )
                    st.plotly_chart(fig_vh, width="stretch")

    # -------------------------------------------------------------------------
    # TAB PIRÂMIDE ETÁRIA (IBGE CENSO 2022 — TABELA 9514) & TAXAS POR PÚBLICO-ALVO
    # -------------------------------------------------------------------------
    with tab_pyr:
        st.subheader(f"👥 Pirâmide Etária (IBGE Censo 2022) & Ritmo por Público-Alvo — {selected_city_name}")
        if not ibge_pyramid_exists() or "pop_0_4_2026" not in municipios_df.columns:
            st.info(
                "Os dados de pirâmide etária (IBGE Tabela 9514) ainda não foram gerados. "
                "Execute `python scripts/enrich_ibge_age.py`."
            )
        else:
            st.caption(
                "Cruza a estrutura etária oficial do **Censo Demográfico IBGE 2022 (Tabela 9514)** "
                "— com recorte exato nas 5 faixas do PNI (0–4, 5–11, 12–17, 18–59 e 60+ anos, escaladas para 2026) — "
                "com as doses aplicadas por faixa etária no PNI para medir o ritmo vacinal sobre o **público-alvo real**."
            )

            p1, p2, p3, p4, p5 = st.columns(5)
            with p1:
                st.metric(
                    "Crianças 0–4 anos (2026)",
                    fmt_int(city_row.get("pop_0_4_2026")),
                    delta=f"{fmt_num(city_row.get('pct_pop_0_4'), 2)}% da pop. (SP: {fmt_num(state_medians.get('pct_pop_0_4'), 2)}%)",
                    delta_color="off",
                )
            with p2:
                st.metric(
                    "Idosos 60+ anos (2026)",
                    fmt_int(city_row.get("pop_60_mais_2026")),
                    delta=f"{fmt_num(city_row.get('pct_pop_60_mais'), 1)}% da pop. (SP: {fmt_num(state_medians.get('pct_pop_60_mais'), 1)}%)",
                    delta_color="off",
                )
            with p3:
                st.metric(
                    "Índice de Envelhecimento",
                    f"{fmt_num(city_row.get('indice_envelhecimento'), 1)}",
                    delta=f"Idosos / 100 jovens 0–14 (SP: {fmt_num(state_medians.get('indice_envelhecimento'), 1)})",
                    delta_color="off",
                )
            with p4:
                r04 = city_row.get("doses_0_4_por_1000_criancas")
                m04 = state_medians.get("doses_0_4_por_1000_criancas")
                d04 = f"{float(r04) - float(m04):+.1f} vs. mediana SP" if pd.notna(r04) and m04 is not None else None
                st.metric(
                    "Ritmo Infantil (0–4 anos)",
                    f"{fmt_num(r04, 1)} / 1k",
                    delta=d04,
                )
            with p5:
                r60 = city_row.get("doses_60_mais_por_1000_idosos")
                m60 = state_medians.get("doses_60_mais_por_1000_idosos")
                d60 = f"{float(r60) - float(m60):+.1f} vs. mediana SP" if pd.notna(r60) and m60 is not None else None
                st.metric(
                    "Ritmo Idosos (60+ anos)",
                    f"{fmt_num(r60, 1)} / 1k",
                    delta=d60,
                )

            pyr_all = load_ibge_age_pyramid()
            city_pyr = pyr_all[pyr_all["codigo_ibge"] == codigo_ibge].sort_values("ordem_faixa").copy()

            pc1, pc2 = st.columns([1.15, 1.0], gap="large")
            with pc1:
                st.plotly_chart(
                    create_age_pyramid_chart(city_pyr, selected_city_name, state_pyr_df=pyr_all),
                    width="stretch",
                )
            with pc2:
                st.plotly_chart(
                    create_age_vaccination_rate_chart(city_row, state_medians, selected_city_name),
                    width="stretch",
                )
                st.caption(
                    "A linha pontilhada na pirâmide representa o perfil etário médio do Estado de São Paulo. "
                    "À direita, o ritmo mensal (doses / 1.000 habitantes da própria faixa etária) corrige a distorção "
                    "demográfica entre cidades mais jovens e mais envelhecidas."
                )

            with st.expander(f"📋 Tabela completa da Pirâmide Etária de {selected_city_name} (21 faixas — IBGE Censo 2022)"):
                if not city_pyr.empty:
                    tot_c = max(int(city_pyr["total"].sum()), 1)
                    tbl_pyr = city_pyr[["faixa_etaria", "homens", "mulheres", "total"]].copy()
                    tbl_pyr["pct_total"] = (tbl_pyr["total"] / tot_c * 100.0).round(2)
                    tbl_pyr = tbl_pyr.rename(
                        columns={
                            "faixa_etaria": "Faixa Etária",
                            "homens": "Homens",
                            "mulheres": "Mulheres",
                            "total": "Total (Censo 2022)",
                            "pct_total": "% da População",
                        }
                    )
                    st.dataframe(tbl_pyr, width="stretch", hide_index=True)
                    st.download_button(
                        label="📥 Baixar pirâmide etária (.csv)",
                        data=tbl_pyr.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"piramide_etaria_{codigo_ibge}.csv",
                        mime="text/csv",
                    )


# =============================================================================
# PÁGINA 4: CAPITAL SP — ANÁLISE INTRA-MUNICIPAL DOS 96 DISTRITOS
# =============================================================================
def render_capital_districts_page(
    ubs_vaccines_df: pd.DataFrame,
    pni_period_label: str,
) -> None:
    st.title("🏙️ Capital de São Paulo — Análise dos 96 Distritos")
    st.caption(
        f"Zoom intra-municipal cruzando população do Censo IBGE 2022 (escalada p/ Est. 2026), "
        f"polígonos oficiais do GeoSampa, 492 UBS SUS (coordenadas refinadas via GeoSampa WFS) e doses PNI ({pni_period_label})."
    )

    if not capital_data_exists():
        st.error(
            "Os dados dos 96 distritos da Capital ainda não foram gerados. "
            "Execute `python scripts/build_capital_districts.py` no terminal."
        )
        return

    dist_df = load_capital_districts()
    dist_gdf = load_capital_districts_geo()
    cap_ubs_df = load_capital_ubs()
    cap_ubs_vac = ubs_vaccines_df[ubs_vaccines_df["codigo_ibge_6"] == 355030].copy()

    # KPIs executivos da Capital
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Distritos (GeoSampa)", fmt_int(len(dist_df)), delta="32 Subprefeituras • 5 Zonas", delta_color="off")
    with c2:
        st.metric("População Est. 2026", f"{dist_df['populacao_estimada_2026'].sum()/1e6:.2f} mi", delta="Censo 2022: 11,45 mi", delta_color="off")
    with c3:
        st.metric("UBS SUS Alocadas", fmt_int(len(cap_ubs_df)), delta=f"{fmt_int(cap_ubs_df['atende_noite'].sum())} noturnas/24h", delta_color="off")
    with c4:
        n_zero = int((dist_df["total_ubs"] == 0).sum())
        st.metric("Distritos sem UBS SUS", fmt_int(n_zero), delta="República, Liberdade e Consolação" if n_zero == 3 else None, delta_color="off")
    with c5:
        n_over30 = int((dist_df["hab_por_ubs"] > 30_000).sum())
        st.metric("Distritos > 30k hab./UBS", fmt_int(n_over30), delta=f"Mediana: {fmt_int(dist_df['hab_por_ubs'].median())} hab./UBS", delta_color="off")

    st.write("")

    # Controles do mapa e filtros
    f1, f2, f3 = st.columns([1.3, 1.0, 1.1])
    with f1:
        cap_metrics = {
            "🎯 Prioridade de Investimento (Score 0–100)": ("score_prioridade", "Prioridade Distrital (0–100)"),
            "🧭 Acessibilidade E2SFCA — IBGE 2022 (UBS / 10k hab.)": ("e2sfca_score", "E2SFCA (UBS / 10k hab.)"),
            "🛡️ E2SFCA SUS-Dependente — ANS (UBS / 10k SUS)": ("e2sfca_score_sus", "E2SFCA SUS (UBS / 10k SUS)"),
            "📏 Distância Média do Morador à UBS (km)": ("dist_media_ubs_km", "Distância Média à UBS (km)"),
            "🏥 Pressão Populacional Bruta (Habitantes / UBS)": ("hab_por_ubs", "Habitantes / UBS"),
            "💉 Ritmo Vacinal (Doses / 1.000 hab.)": ("doses_por_1000_hab", "Doses / 1.000 hab."),
            "⚡ Carga por Posto (Doses / UBS Ativa)": ("doses_por_ubs", "Doses / UBS Ativa"),
            "👥 Densidade Demográfica (hab./km²)": ("densidade_demografica", "Hab. / km²"),
        }
        cap_metrics = {k: v for k, v in cap_metrics.items() if v[0] in dist_df.columns}
        chosen_cap_m = st.selectbox("Indicador no Mapa dos 96 Distritos:", list(cap_metrics.keys()))
        cm_col, cm_label = cap_metrics[chosen_cap_m]

    with f2:
        zonas_list = ["Todas as 5 Zonas", "Zona Leste", "Zona Sul", "Zona Norte", "Zona Oeste", "Centro"]
        selected_zona = st.selectbox("Filtrar por Zona:", zonas_list)

    filtered_dist = dist_df if selected_zona == "Todas as 5 Zonas" else dist_df[dist_df["zona"] == selected_zona].copy()
    filtered_gdf = dist_gdf if selected_zona == "Todas as 5 Zonas" else dist_gdf[dist_gdf["zona"] == selected_zona].copy()
    filtered_ubs = cap_ubs_df if selected_zona == "Todas as 5 Zonas" else cap_ubs_df[cap_ubs_df["zona"] == selected_zona].copy()

    with f3:
        dist_names_sorted = sorted(filtered_dist["distrito"].tolist())
        highlight_opt = st.selectbox("Dar zoom / destacar um distrito:", ["Visão geral"] + dist_names_sorted)
        highlight_dist = None if highlight_opt == "Visão geral" else highlight_opt

    # Mapa Folium dos 96 distritos + UBS
    st.subheader(f"Mapa Interativo da Capital — {cm_label}")
    cap_map = create_capital_districts_folium_map(
        distritos_gdf=filtered_gdf,
        ubs_capital_df=filtered_ubs,
        metric_col=cm_col,
        metric_label=cm_label,
        highlight_district=highlight_dist,
    )
    st_folium(cap_map, width=None, height=560, returned_objects=[], key=f"cap_dist_map_{selected_zona}_{cm_col}_{highlight_dist}")
    st.caption(
        "🟢 Verde: UBS turno noturno/24h | 🔵 Azul: UBS diurna | Vinho escuro (em Hab./UBS): distritos sem nenhuma UBS SUS. "
        "Passe o mouse sobre qualquer distrito ou clique em uma UBS para ver doses e vacinas aplicadas."
    )

    st.divider()

    # Gráficos analíticos: 5 Zonas + Dispersão de Sobrecarga
    g1, g2 = st.columns([1.0, 1.2], gap="large")
    with g1:
        st.plotly_chart(create_capital_zones_chart(dist_df), width="stretch")
    with g2:
        st.plotly_chart(create_capital_overload_scatter(filtered_dist), width="stretch")

    st.info(
        "**Leitura Estratégica da Capital:** As Zonas Leste e Sul concentram a maior rede de UBS (~22k–23k hab./UBS) "
        "e atingem os maiores ritmos vacinais no SUS (51,8–55,8 doses/1k hab.). Já distritos no Centro (República, Liberdade, "
        "Consolação com 0 UBS SUS), Zona Oeste (Pinheiros, Jardim Paulista) e bolsões como Santana, Tatuapé, Vila Mariana e Perus "
        "apresentam altíssima razão habitantes/UBS — onde os poucos postos existentes operam sob carga intensa (ex.: UBS Nossa Senhora do Brasil com >4.000 doses/mês)."
    )

    st.divider()

    # Ranking dos distritos + Raio-X individual do distrito
    st.subheader(f"🎯 Ranking dos Distritos — {selected_zona}")
    cols_d = [
        "ranking_prioridade",
        "distrito",
        "zona",
        "subprefeitura",
        "populacao_estimada_2026",
        "densidade_demografica",
        "total_ubs",
        "ubs_turno_noturno",
        "hab_por_ubs",
        "doses_aplicadas_mes",
        "doses_por_1000_hab",
        "doses_por_ubs",
        "score_prioridade",
        "faixa_prioridade",
    ]
    rename_d = {
        "ranking_prioridade": "# Capital",
        "distrito": "Distrito",
        "zona": "Zona",
        "subprefeitura": "Subprefeitura",
        "populacao_estimada_2026": "Pop. Est. 2026",
        "densidade_demografica": "Hab./km²",
        "total_ubs": "UBS",
        "ubs_turno_noturno": "Noturnas",
        "hab_por_ubs": "Hab./UBS",
        "doses_aplicadas_mes": f"Doses ({pni_period_label})",
        "doses_por_1000_hab": "Doses/1k",
        "doses_por_ubs": "Doses/UBS",
        "score_prioridade": "Score (0–100)",
        "faixa_prioridade": "Prioridade",
    }
    st.dataframe(
        filtered_dist.sort_values("score_prioridade", ascending=False)[cols_d].rename(columns=rename_d),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("🔎 Raio-X por Distrito e Postos (UBS)")
    if not dist_names_sorted:
        st.info("Nenhum distrito encontrado para o filtro selecionado.")
        return
    default_d = highlight_dist if highlight_dist in dist_names_sorted else (
        "Grajaú" if "Grajaú" in dist_names_sorted else dist_names_sorted[0]
    )
    sel_dist = st.selectbox(
        "Escolha um distrito da Capital para inspecionar suas UBS e vacinas aplicadas:",
        options=dist_names_sorted,
        index=dist_names_sorted.index(default_d),
    )

    d_row = dist_df[dist_df["distrito"] == sel_dist].iloc[0]
    d_ubs = cap_ubs_df[cap_ubs_df["distrito"] == sel_dist].sort_values("doses_aplicadas_mes", ascending=False)

    dm1, dm2, dm3, dm4, dm5 = st.columns(5)
    with dm1:
        st.metric("População 2026", fmt_int(d_row["populacao_estimada_2026"]), delta=f"Área: {fmt_num(d_row['area_km2'], 1)} km²", delta_color="off")
    with dm2:
        st.metric("Densidade", f"{fmt_int(d_row['densidade_demografica'])} hab./km²", delta=f"{d_row['zona']} • {d_row['subprefeitura']}", delta_color="off")
    with dm3:
        st.metric("UBS no Distrito", fmt_int(d_row["total_ubs"]), delta=f"{fmt_int(d_row['ubs_turno_noturno'])} noturnas/24h", delta_color="off")
    with dm4:
        st.metric("Habitantes / UBS", fmt_int(d_row["hab_por_ubs"]) if pd.notna(d_row["hab_por_ubs"]) else "Sem UBS", delta=f"Doses/UBS: {fmt_int(d_row['doses_por_ubs'])}", delta_color="off")
    with dm5:
        st.metric("Prioridade Distrital", f"{d_row['score_prioridade']:.1f} / 100", delta=f"{d_row['faixa_prioridade']} (#{int(d_row['ranking_prioridade'])}/96)", delta_color="off")

    if not d_ubs.empty:
        du1, du2 = st.columns([1.15, 1.0], gap="large")
        with du1:
            st.plotly_chart(create_ubs_workload_chart(d_ubs, f"Distrito {sel_dist}", top_n=15), width="stretch")
        with du2:
            # Soma vacinas de todas as UBS daquele distrito
            d_cnes_set = set(d_ubs["codigo_cnes"].str.zfill(7))
            d_vacs = (
                cap_ubs_vac[cap_ubs_vac["codigo_cnes"].str.zfill(7).isin(d_cnes_set)]
                .groupby("vacina", as_index=False)["doses"]
                .sum()
            )
            if not d_vacs.empty:
                st.plotly_chart(create_ubs_vaccines_chart(d_vacs, f"Todas as UBS de {sel_dist}"), width="stretch")
            else:
                st.info("Sem detalhamento de vacinas no período para este distrito.")

        with st.expander(f"📋 Lista de UBS no distrito {sel_dist} ({len(d_ubs)} unidades)"):
            st.dataframe(
                d_ubs[["codigo_cnes", "nome_fantasia", "bairro", "doses_aplicadas_mes", "top_vacinas_resumo", "turno_atendimento", "atende_noite"]].rename(
                    columns={
                        "codigo_cnes": "CNES",
                        "nome_fantasia": "UBS",
                        "bairro": "Bairro",
                        "doses_aplicadas_mes": f"Doses ({pni_period_label})",
                        "top_vacinas_resumo": "Principais Vacinas",
                        "turno_atendimento": "Turno",
                        "atende_noite": "Noturno/24h",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
    else:
        st.warning(
            f"O distrito **{sel_dist}** ({fmt_int(d_row['populacao_estimada_2026'])} habitantes) não possui nenhuma UBS SUS "
            "alocada em seu território — moradores dependem de postos em distritos vizinhos ou da rede privada."
        )

    # -------------------------------------------------------------------------
    # SEÇÃO CIENTÍFICA: SETORES CENSITÁRIOS (IBGE 2022) + VORONOI + E2SFCA + LISA
    # -------------------------------------------------------------------------
    if "e2sfca_score" in dist_df.columns and capital_voronoi_exists():
        st.divider()
        st.subheader("🔬 Rigor Geoespacial (Setores Censitários IBGE 2022 + E2SFCA + LISA)")
        st.caption(
            "Análise sobre os **27.301 setores censitários do Censo IBGE 2022** em SIRGAS 2000 (EPSG:31983), "
            "eliminando distorções de áreas desabitadas (Voronoi populacional) e viés de fronteira administrativa (MAUP via E2SFCA, Luo & Qi 2009)."
        )

        tab_vor_pop, tab_e2sfca, tab_cap_lisa, tab_mclp = st.tabs(
            [
                "🗺️ Voronoi Ponderado por População (489 Células)",
                "📐 E2SFCA & Efeito MAUP (27.301 Setores)",
                "🧭 Autocorrelação Espacial LISA (96 Distritos)",
                "📍 Onde Abrir Novas Salas (MCLP)",
            ]
        )

        with tab_mclp:
            if capital_demand_exists():
                render_mclp_tab()
            else:
                st.info("Execute `python scripts/build_capital_location_allocation.py` para gerar a base de demanda por setor censitário.")

        with tab_vor_pop:
            vor_gdf = load_capital_voronoi_geo()
            vor_filtered = vor_gdf if selected_zona == "Todas as 5 Zonas" else vor_gdf[vor_gdf["zona"] == selected_zona].copy()

            vor_m_opts = {
                "👥 População Residente na Célula Voronoi (Est. 2026)": ("populacao_voronoi_2026", "População na Célula Voronoi (2026)"),
                "🛡️ População Exclusivamente SUS na Célula (ANS)": ("populacao_sus_voronoi", "Pop. SUS-dep. na Célula Voronoi"),
                "📏 Distância Média do Morador até a UBS (km)": ("dist_media_morador_km", "Distância Média do Morador (km)"),
            }
            sel_vor_m = st.selectbox("Colorir as células de Voronoi por:", list(vor_m_opts.keys()), key="cap_vor_metric")
            vm_col, vm_label = vor_m_opts[sel_vor_m]

            vor_map = create_capital_voronoi_folium_map(
                voronoi_gdf=vor_filtered,
                ubs_capital_df=filtered_ubs,
                metric_col=vm_col,
                metric_label=vm_label,
                highlight_district=highlight_dist,
            )
            st_folium(vor_map, width=None, height=540, returned_objects=[], key=f"cap_vor_map_{selected_zona}_{vm_col}_{highlight_dist}")

            st.markdown("#### 🏥 Top 15 Células de Voronoi com Maior População Real Residente")
            v_cols = [
                "nome_fantasia",
                "distrito",
                "zona",
                "setores_censitarios",
                "area_voronoi_km2",
                "area_urbana_km2",
                "populacao_voronoi_2026",
                "populacao_sus_voronoi",
                "dist_media_morador_km",
                "doses_aplicadas_mes",
            ]
            st.dataframe(
                vor_filtered.sort_values("populacao_voronoi_2026", ascending=False)
                .head(15)[v_cols]
                .rename(
                    columns={
                        "nome_fantasia": "UBS (Célula Voronoi)",
                        "distrito": "Distrito",
                        "zona": "Zona",
                        "setores_censitarios": "Setores IBGE",
                        "area_voronoi_km2": "Área Total (km²)",
                        "area_urbana_km2": "Área Urbana (km²)",
                        "populacao_voronoi_2026": "Pop. Real Voronoi",
                        "populacao_sus_voronoi": "Pop. SUS Voronoi",
                        "dist_media_morador_km": "Dist. Média (km)",
                        "doses_aplicadas_mes": f"Doses ({pni_period_label})",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        with tab_e2sfca:
            meta_all = load_metadata()
            e2_meta = meta_all.get("capital_e2sfca", {})
            em1, em2, em3, em4, em5 = st.columns(5)
            with em1:
                st.metric("Distância Média (Pop.)", f"{e2_meta.get('dist_media_pop_km', 0):.2f} km", delta=f"P90: {e2_meta.get('dist_p90_pop_km', 0):.2f} km", delta_color="off")
            with em2:
                st.metric("Moradores a ≤ 1 km", f"{e2_meta.get('pct_pop_ate_1km', 0):.1f}%", delta=f"> 2 km: {e2_meta.get('pct_pop_acima_2km', 0):.1f}%", delta_color="off")
            with em3:
                st.metric("E2SFCA Médio (Bruto)", f"{e2_meta.get('e2sfca_medio_ubs_10k', 0):.3f}", delta="UBS efetivas / 10k hab.", delta_color="off")
            with em4:
                st.metric("E2SFCA SUS-Dep. (ANS)", f"{e2_meta.get('e2sfca_medio_sus_ubs_10k', 0):.3f}", delta="Meta MS = 0,833 / 10k", delta_color="off")
            with em5:
                st.metric("Spearman (Hab/UBS vs E2SFCA)", f"{e2_meta.get('spearman_hab_ubs_vs_e2sfca', 0):.3f}", delta="Efeito fronteira (MAUP)", delta_color="off")

            st.info(
                "**Evidência do Efeito MAUP (Fronteira Administrativa):** Distritos sem UBS dentro do próprio limite "
                "(República, Liberdade, Consolação) têm moradores a **0,78–1,31 km** de UBS vizinhas, enquanto o E2SFCA "
                "(raio flutuante de 3 km com decaimento gaussiano `[1,00; 0,68; 0,22]`) revela que **Jardim Paulista (0,100)**, "
                "**Vila Mariana (0,132)** e **Bela Vista (0,135)** possuem a menor razão efetiva de oferta/demanda de UBS por 10k habitantes."
            )

            e2_cols = [
                "ranking_e2sfca",
                "distrito",
                "zona",
                "total_ubs",
                "hab_por_ubs",
                "e2sfca_score",
                "e2sfca_score_sus",
                "dist_media_ubs_km",
                "dist_p90_ubs_km",
                "pct_pop_ate_1km",
                "pct_pop_acima_2km",
            ]
            st.dataframe(
                filtered_dist.sort_values("e2sfca_score", ascending=True)[e2_cols].rename(
                    columns={
                        "ranking_e2sfca": "# E2SFCA (1=pior)",
                        "distrito": "Distrito",
                        "zona": "Zona",
                        "total_ubs": "UBS",
                        "hab_por_ubs": "Hab./UBS (Bruto)",
                        "e2sfca_score": "E2SFCA (UBS/10k)",
                        "e2sfca_score_sus": "E2SFCA SUS/10k",
                        "dist_media_ubs_km": "Dist. Média (km)",
                        "dist_p90_ubs_km": "Dist. P90 (km)",
                        "pct_pop_ate_1km": "% Pop ≤ 1km",
                        "pct_pop_acima_2km": "% Pop > 2km",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        with tab_cap_lisa:
            cl1, cl2 = st.columns([2.0, 1.0])
            with cl1:
                cap_lisa_opts = {
                    "🎯 Prioridade Distrital (Score 0–100)": ("score_prioridade", "Prioridade Distrital (0–100)"),
                    "🧭 Acessibilidade Espacial E2SFCA (UBS/10k)": ("e2sfca_score", "E2SFCA (UBS/10k)"),
                    "📏 Distância Média do Morador à UBS (km)": ("dist_media_ubs_km", "Distância Média (km)"),
                    "🏥 Pressão Populacional (Hab./UBS)": ("hab_por_ubs", "Habitantes / UBS"),
                }
                sel_cap_lisa = st.selectbox("Variável para Análise LISA (96 distritos):", list(cap_lisa_opts.keys()), key="cap_lisa_metric")
                cl_col, cl_label = cap_lisa_opts[sel_cap_lisa]
            with cl2:
                st.write("")
                use_fdr_cap = st.checkbox("Aplicar ajuste FDR", value=False, key="cap_lisa_fdr")

            cap_gdf_lisa, cap_lisa_res = load_capital_moran_lisa(cl_col, permutations=999)
            cap_counts = cap_lisa_res.cluster_counts_fdr if use_fdr_cap else cap_lisa_res.cluster_counts

            cm1, cm2, cm3, cm4 = st.columns(4)
            with cm1:
                st.metric("Moran's I (96 Distritos)", f"{cap_lisa_res.moran_i:+.4f}", delta=f"z = {cap_lisa_res.z_score:+.2f}", delta_color="off")
            with cm2:
                st.metric("p-valor (999 perm.)", f"{cap_lisa_res.p_value_perm:.4f}", delta="Significativo" if cap_lisa_res.p_value_perm < 0.05 else "NS", delta_color="off")
            with cm3:
                st.metric("Hotspots (Alto-Alto)", fmt_int(cap_counts.get("Alto-Alto (Hotspot)", 0)), delta="Distritos críticos agrupados", delta_color="off")
            with cm4:
                st.metric("Coldspots (Baixo-Baixo)", fmt_int(cap_counts.get("Baixo-Baixo (Coldspot)", 0)), delta="Distritos baixos agrupados", delta_color="off")

            st.info(cap_lisa_res.interpretation_pt())

            cl_m, cl_s = st.columns([1.15, 1.0], gap="medium")
            with cl_m:
                st.plotly_chart(
                    create_lisa_cluster_map(
                        gdf=cap_gdf_lisa,
                        lisa_df=cap_lisa_res.results_df,
                        id_col="codigo_distrito_ibge",
                        name_col="distrito",
                        metric_col=cl_col,
                        metric_label=cl_label,
                        title=f"Clusters LISA na Capital SP — {cl_label}",
                        use_fdr=use_fdr_cap,
                        simplify_tol=0.0005,
                    ),
                    width="stretch",
                )
            with cl_s:
                st.plotly_chart(
                    create_moran_scatter_plot(
                        gdf=cap_gdf_lisa,
                        lisa_df=cap_lisa_res.results_df,
                        name_col="distrito",
                        metric_label=cl_label,
                        moran_i=cap_lisa_res.moran_i,
                        z_score=cap_lisa_res.z_score,
                        p_val=cap_lisa_res.p_value_perm,
                        use_fdr=use_fdr_cap,
                    ),
                    width="stretch",
                )


# =============================================================================
# PÁGINA 5: CONSULTA DE UBS — BUSCA E RAIO-X COMPLETO POR POSTO SUS
# =============================================================================
def _clear_ubs_filters() -> None:
    st.session_state["ubs_search_query"] = ""
    st.session_state["ubs_filter_city"] = "Todos os 645 municípios"
    st.session_state["ubs_filter_turno"] = "Todos"


def render_ubs_search_page(
    municipios_df: pd.DataFrame,
    ubs_df: pd.DataFrame,
    ubs_vaccines_df: pd.DataFrame,
    pni_period_label: str,
) -> None:
    st.title("🏥 Consulta de UBS — Raio-X por Unidade de Saúde")
    st.caption(
        f"Pesquise qualquer uma das **{fmt_int(len(ubs_df))} UBS / Postos SUS** do Estado de São Paulo por "
        f"nome, código CNES, bairro, endereço, CEP, distrito ou município para inspecionar cadastro oficial (CNES), "
        f"localização, entorno, vacinas aplicadas ({pni_period_label}) e série histórica (2020–2026)."
    )

    catalog = build_ubs_search_catalog(ubs_df, municipios_df)

    if "ubs_search_query" not in st.session_state:
        st.session_state["ubs_search_query"] = ""
    if "ubs_filter_city" not in st.session_state:
        st.session_state["ubs_filter_city"] = "Todos os 645 municípios"
    if "ubs_filter_turno" not in st.session_state:
        st.session_state["ubs_filter_turno"] = "Todos"

    # Barra de pesquisa e filtros
    with st.container(border=True):
        s1, s2, s3 = st.columns([2.2, 1.15, 0.85])
        with s1:
            query_raw = st.text_input(
                "🔎 Pesquisar UBS (nome, CNES, bairro, rua, CEP ou distrito):",
                placeholder="Ex.: Vila Gumercindo, 2787598, Ricardo Jafet, Campo Limpo...",
                key="ubs_search_query",
            )
        with s2:
            city_opts = ["Todos os 645 municípios"] + sorted(catalog["municipio"].dropna().unique().tolist())
            if st.session_state["ubs_filter_city"] not in city_opts:
                st.session_state["ubs_filter_city"] = "Todos os 645 municípios"
            sel_city_filter = st.selectbox(
                "Filtrar por município:",
                options=city_opts,
                key="ubs_filter_city",
            )
        with s3:
            sel_turno_filter = st.selectbox(
                "Turno:",
                options=["Todos", "Noturno / 24h", "Apenas Diurno"],
                key="ubs_filter_turno",
            )

        filtered = catalog
        if sel_city_filter != "Todos os 645 municípios":
            filtered = filtered[filtered["municipio"] == sel_city_filter]
        if sel_turno_filter == "Noturno / 24h":
            filtered = filtered[filtered["atende_noite"]]
        elif sel_turno_filter == "Apenas Diurno":
            filtered = filtered[~filtered["atende_noite"]]

        norm_q = _normalize_text(query_raw)
        if norm_q:
            tokens = [tok for tok in norm_q.split() if tok]
            mask = pd.Series(True, index=filtered.index)
            for tok in tokens:
                mask &= filtered["_search_blob"].str.contains(tok, regex=False, na=False)
            filtered = filtered[mask].copy()
            if not filtered.empty:
                filtered["_exact_name"] = filtered["_name_norm"].str.contains(norm_q, regex=False, na=False).astype(int)
                filtered["_prefix_name"] = filtered["_name_norm"].str.startswith(norm_q, na=False).astype(int)
                filtered = filtered.sort_values(
                    ["_prefix_name", "_exact_name", "doses_aplicadas_mes"],
                    ascending=[False, False, False],
                )
        else:
            filtered = filtered.sort_values("doses_aplicadas_mes", ascending=False)

        filtered = filtered.reset_index(drop=True)

        if filtered.empty:
            st.warning(
                "Nenhuma UBS encontrada com os critérios informados. "
                "Tente remover acentos, usar menos termos ou limpar os filtros."
            )
            st.button("Limpar busca e filtros", on_click=_clear_ubs_filters)
            return

        # Seletor da unidade dentre os resultados
        n_found = len(filtered)
        cnes_list = filtered["codigo_cnes"].tolist()
        label_map = dict(zip(filtered["codigo_cnes"], filtered["_select_label"]))

        prev_cnes = st.session_state.get("selected_ubs_cnes")
        default_idx = cnes_list.index(prev_cnes) if prev_cnes in cnes_list else 0

        res_c1, res_c2 = st.columns([3.0, 0.9])
        with res_c1:
            sel_cnes = st.selectbox(
                f"Selecione a UBS ({fmt_int(n_found)} {'unidade encontrada' if n_found == 1 else 'unidades encontradas'}):",
                options=cnes_list,
                index=default_idx,
                format_func=lambda c: label_map[c],
            )
            st.session_state["selected_ubs_cnes"] = sel_cnes
        with res_c2:
            st.write("")
            st.write("")
            st.button("Limpar filtros", width="stretch", on_click=_clear_ubs_filters)

    # Dados da UBS selecionada
    sel_row = filtered[filtered["codigo_cnes"] == sel_cnes].iloc[0]
    ubs_name = str(sel_row["nome_fantasia"])
    city_name = str(sel_row.get("municipio") or "Não informado")
    ibge_6 = int(sel_row["codigo_ibge_6"])
    is_night = bool(sel_row.get("atende_noite", False))
    doses_mes = int(sel_row.get("doses_aplicadas_mes", 0) or 0)
    is_capital = ibge_6 == 355030

    city_ubs = catalog[catalog["codigo_ibge_6"] == ibge_6].copy()
    city_median_doses = float(city_ubs["doses_aplicadas_mes"].median()) if not city_ubs.empty else 0.0
    city_total_doses = int(city_ubs["doses_aplicadas_mes"].sum()) if not city_ubs.empty else 0
    share_city_pct = (doses_mes / city_total_doses * 100.0) if city_total_doses > 0 else 0.0

    # Vacinas aplicadas na UBS no período atual
    ubs_vacs = ubs_vaccines_df[ubs_vaccines_df["codigo_cnes"].astype(str).str.zfill(7) == sel_cnes].copy()
    ubs_vacs = ubs_vacs.sort_values("doses", ascending=False).reset_index(drop=True)

    # UBS vizinhas (Haversine em todo o estado)
    nearby_ubs, nearest_dist_km, count_2km, count_5km = _compute_nearby_ubs(catalog, sel_row, top_n=10)

    # Dados territoriais Voronoi (Capital SP — com fallback espacial para UBS co-localizadas)
    vor_row = None
    if is_capital and capital_voronoi_exists():
        vor_gdf = load_capital_voronoi_geo()
        vor_match = vor_gdf[vor_gdf["codigo_cnes"].astype(str).str.zfill(7) == sel_cnes]
        if vor_match.empty and pd.notna(sel_row.get("latitude")) and pd.notna(sel_row.get("longitude")):
            pt = Point(float(sel_row["longitude"]), float(sel_row["latitude"]))
            vor_match = vor_gdf[vor_gdf.geometry.covers(pt)]
        if not vor_match.empty:
            vor_row = vor_match.iloc[0]

    # Alerta MCLP (se a UBS estiver no Top 10 de extensão de turno noturno da Capital)
    mclp_prio = load_mclp_extended_hours_priority()
    mclp_hit = (
        mclp_prio[mclp_prio["codigo_cnes"] == sel_cnes]
        if not mclp_prio.empty and "codigo_cnes" in mclp_prio.columns
        else pd.DataFrame()
    )

    st.write("")

    # Cabeçalho da ficha da UBS
    h_left, h_right = st.columns([3.0, 1.0])
    with h_left:
        turno_color = "#059669" if is_night else "#0284C7"
        turno_badge = "Turno Noturno / 24h" if is_night else "Turno Diurno"
        loc_bits = [f"<b>{html.escape(city_name)}</b>"]
        if pd.notna(sel_row.get("distrito")):
            loc_bits.append(f"Distrito: <b>{html.escape(str(sel_row['distrito']))}</b>")
        if pd.notna(sel_row.get("subprefeitura")):
            loc_bits.append(f"Subprefeitura: <b>{html.escape(str(sel_row['subprefeitura']))}</b>")
        if pd.notna(sel_row.get("zona")):
            loc_bits.append(f"<b>{html.escape(str(sel_row['zona']))}</b>")
        elif pd.notna(sel_row.get("regiao_imediata")):
            loc_bits.append(f"Região: <b>{html.escape(str(sel_row['regiao_imediata']))}</b>")

        tipo_safe = html.escape(_clean_text(sel_row.get("tipo_unidade"), "UBS"))
        st.subheader(f"🏥 {ubs_name}")
        st.markdown(
            f"CNES: **`{sel_cnes}`** | Tipo: **{tipo_safe}** | "
            + " · ".join(loc_bits)
            + f" &nbsp;&nbsp;<span class='crit-badge' style='background:{turno_color};'>{turno_badge}</span>",
            unsafe_allow_html=True,
        )
    with h_right:
        st.write("")
        if city_name in municipios_df["municipio"].values:
            st.button(
                f"🗺️ Diagnóstico de {city_name}",
                width="stretch",
                key=f"ubs_to_city_{sel_cnes}",
                on_click=navigate_to,
                args=("🗺️ Análise Municipal Detalhada", city_name),
            )

    if not mclp_hit.empty:
        mh = mclp_hit.iloc[0]
        st.info(
            f"🌙 **Prioridade #{int(mh['ordem'])} no modelo MCLP (Capital SP) para extensão de turno noturno:** "
            f"estender o horário desta UBS alcançaria **+{fmt_int(mh['ganho_pop'])} moradores SUS-dependentes** "
            "atualmente sem posto noturno em um raio de 1,5 km."
        )

    # KPIs principais da UBS (3 + 2 colunas para evitar truncamento em telas com barra lateral aberta)
    k1, k2, k3 = st.columns(3)
    with k1:
        diff_med = doses_mes - city_median_doses
        st.metric(
            f"Doses Aplicadas ({pni_period_label})",
            fmt_int(doses_mes),
            delta=f"{diff_med:+.0f} vs. mediana municipal ({fmt_int(city_median_doses)})",
        )
    with k2:
        st.metric(
            f"Ranking em {city_name}",
            f"#{int(sel_row['rank_mun'])} / {fmt_int(sel_row['total_ubs_mun'])}",
            delta=f"{fmt_num(share_city_pct, 2)}% das doses da cidade",
            delta_color="off",
        )
    with k3:
        st.metric(
            "Ranking no Estado (SP)",
            f"#{fmt_int(sel_row['rank_sp'])} / {fmt_int(len(catalog))}",
            delta="Posto ativo no PNI" if doses_mes > 0 else "Sem registro no período",
            delta_color="normal" if doses_mes > 0 else "off",
        )

    k4, k5 = st.columns(2)
    with k4:
        n_vacs = len(ubs_vacs)
        top_v_txt = (
            f"Líder: {ubs_vacs.iloc[0]['vacina']} ({fmt_int(ubs_vacs.iloc[0]['doses'])} doses)"
            if n_vacs > 0
            else "Sem vacinas registradas"
        )
        st.metric("Imunobiológicos Aplicados no Posto", fmt_int(n_vacs), delta=top_v_txt, delta_color="off")
    with k5:
        st.metric(
            "UBS Vizinha Mais Próxima",
            f"{fmt_num(nearest_dist_km, 2)} km" if nearest_dist_km is not None else "—",
            delta=f"{fmt_int(count_2km)} unidades em ≤ 2 km · {fmt_int(count_5km)} em ≤ 5 km",
            delta_color="off",
        )

    st.write("")

    # Abas detalhadas da UBS
    tab_info, tab_vacs, tab_hist = st.tabs(
        [
            "📋 Ficha Cadastral, Mapa & Entorno",
            f"💉 Vacinas Aplicadas & Carga ({pni_period_label})",
            "📈 Série Histórica do Posto (2020–2026)",
        ]
    )

    # -------------------------------------------------------------------------
    # ABA 1: FICHA CADASTRAL COMPLETA + MAPA + VORONOI + VIZINHAS
    # -------------------------------------------------------------------------
    with tab_info:
        col_card, col_map = st.columns([1.05, 1.55], gap="large")
        with col_card:
            with st.container(border=True):
                st.markdown("#### 📋 Dados Oficiais do Estabelecimento (CNES)")
                logr = _clean_text(sel_row.get("logradouro"), "")
                num = _clean_text(sel_row.get("numero"), "")
                endereco_full = f"{logr}, {num}".strip(", ") if (logr or num) else "Não informado"
                bairro = _clean_text(sel_row.get("bairro"), "Não informado")
                cep_fmt = _format_cep(sel_row.get("cep"))
                telefone = _clean_text(sel_row.get("telefone"), "Não informado")
                turno_desc = _clean_text(sel_row.get("turno_atendimento"), "Não informado")
                tipo_unidade_txt = _clean_text(sel_row.get("tipo_unidade"), "Não informado")
                lat_val = float(sel_row["latitude"])
                lon_val = float(sel_row["longitude"])

                st.markdown(
                    f"""
                    - **Nome Fantasia:** {ubs_name}
                    - **Código CNES:** `{sel_cnes}`
                    - **Tipo de Unidade:** {tipo_unidade_txt}
                    - **Endereço:** {endereco_full}
                    - **Bairro:** {bairro}
                    - **CEP:** `{cep_fmt}`
                    - **Município:** {city_name} (IBGE `{int(sel_row['codigo_ibge']) if pd.notna(sel_row.get('codigo_ibge')) else ibge_6}`)
                    """
                )
                if is_capital and pd.notna(sel_row.get("distrito")):
                    st.markdown(
                        f"""
                        - **Distrito (GeoSampa):** {sel_row['distrito']}
                        - **Subprefeitura / Zona:** {sel_row.get('subprefeitura', '—')} · {sel_row.get('zona', '—')}
                        """
                    )
                st.markdown(
                    f"""
                    - **Telefone:** {telefone}
                    - **Turno de Atendimento:** {turno_desc}
                    - **Atende à Noite / 24h:** {"Sim ✅" if is_night else "Não (diurno)"}
                    - **Coordenadas (WGS84):** `{lat_val:.6f}, {lon_val:.6f}`
                    - **Mapa externo:** [📍 Abrir localização no Google Maps](https://www.google.com/maps?q={lat_val:.6f},{lon_val:.6f})
                    """
                )

            with st.container(border=True):
                st.markdown(f"#### 🏛️ Contexto do Município ({city_name})")
                ipv_s = sel_row.get("ipv_score")
                ipv_f = sel_row.get("ipv_faixa", "—")
                ipv_r = sel_row.get("ipv_ranking_sp")
                st.markdown(
                    f"""
                    - **Porte Populacional:** {sel_row.get('porte_populacional', '—')} ({fmt_int(sel_row.get('populacao_estimada_2026'))} hab.)
                    - **IPV Municipal:** **{fmt_num(ipv_s, 1)} / 100** ({ipv_f} · #{fmt_int(ipv_r)}/645)
                    - **Pressão na Rede:** {fmt_int(sel_row.get('hab_por_ubs'))} hab./UBS ({fmt_int(sel_row['total_ubs_mun'])} UBS na cidade)
                    - **Ritmo Vacinal Municipal:** {fmt_num(sel_row.get('doses_por_1000_hab'), 1)} doses / 1.000 hab.
                    """
                )

        with col_map:
            st.markdown("#### 🗺️ Localização, Área de Influência e UBS Vizinhas")
            ubs_map = create_ubs_detail_folium_map(
                ubs_row=sel_row,
                nearby_ubs_df=nearby_ubs,
                voronoi_row=vor_row,
            )
            st_folium(
                ubs_map,
                width=None,
                height=520,
                returned_objects=[],
                key=f"ubs_detail_map_{sel_cnes}",
            )
            st.caption(
                "🔴 Pino vermelho: UBS selecionada · 🟢 Verde: vizinha noturna/24h · 🔵 Azul: vizinha diurna · "
                "Círculos tracejados: raios de 1 km e 2 km"
                + (" · Polígono verde-água: Célula de Voronoi (IBGE 2022)." if vor_row is not None else ".")
            )

        # Métricas territoriais da Célula de Voronoi (Capital SP — Setores Censitários IBGE 2022)
        if vor_row is not None:
            st.divider()
            st.markdown("#### 📐 Área de Influência Territorial da UBS (Voronoi × Setores Censitários IBGE 2022 & E2SFCA)")
            st.caption(
                "Indicadores geoespaciais calculados sobre a célula de Voronoi desta UBS cruzada com os setores "
                "censitários do Censo IBGE 2022 (escalados para 2026), ajuste de planos privados ANS e E2SFCA."
            )
            v1, v2, v3 = st.columns(3)
            with v1:
                st.metric(
                    "População na Célula (2026)",
                    fmt_int(vor_row.get("populacao_voronoi_2026")),
                    delta=f"Censo 2022: {fmt_int(vor_row.get('populacao_voronoi_2022'))}",
                    delta_color="off",
                )
            with v2:
                st.metric(
                    "População SUS-Dependente",
                    fmt_int(vor_row.get("populacao_sus_voronoi")),
                    delta=f"{fmt_int(vor_row.get('setores_censitarios'))} setores IBGE",
                    delta_color="off",
                )
            with v3:
                st.metric(
                    "Área da Célula Voronoi",
                    f"{fmt_num(vor_row.get('area_voronoi_km2'), 2)} km²",
                    delta=f"Urbana: {fmt_num(vor_row.get('area_urbana_km2'), 2)} km²",
                    delta_color="off",
                )
            v4, v5 = st.columns(2)
            with v4:
                st.metric(
                    "Dist. Média Morador → UBS",
                    f"{fmt_num(vor_row.get('dist_media_morador_km'), 2)} km",
                    delta=f"Ritmo na célula: {fmt_num(vor_row.get('doses_por_1000_hab_voronoi'), 1)} doses/1k hab.",
                    delta_color="off",
                )
            with v5:
                st.metric(
                    "Demanda Ponderada E2SFCA",
                    fmt_int(vor_row.get("e2sfca_demanda_ponderada")),
                    delta=f"Razão oferta Rⱼ: {fmt_num(vor_row.get('e2sfca_r_j_por_10k'), 4)} UBS/10k hab.",
                    delta_color="off",
                )

        # Tabela das 10 UBS vizinhas mais próximas + salto rápido
        st.divider()
        st.markdown("#### 🧭 10 UBS Mais Próximas (Raio Geográfico — SP)")
        if not nearby_ubs.empty:
            nb_cols = [
                c
                for c in [
                    "distancia_km",
                    "nome_fantasia",
                    "codigo_cnes",
                    "municipio",
                    "bairro",
                    "doses_aplicadas_mes",
                    "atende_noite",
                    "turno_atendimento",
                ]
                if c in nearby_ubs.columns
            ]
            nb_disp = nearby_ubs[nb_cols].copy()
            nb_disp["distancia_km"] = nb_disp["distancia_km"].round(2)
            st.dataframe(
                nb_disp.rename(
                    columns={
                        "distancia_km": "Distância (km)",
                        "nome_fantasia": "UBS Vizinha",
                        "codigo_cnes": "CNES",
                        "municipio": "Município",
                        "bairro": "Bairro",
                        "doses_aplicadas_mes": f"Doses ({pni_period_label})",
                        "atende_noite": "Noturno/24h",
                        "turno_atendimento": "Turno",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            nb_c1, nb_c2 = st.columns([2.5, 1.0])
            with nb_c1:
                nb_cnes_opts = nearby_ubs["codigo_cnes"].tolist()
                nb_labels = {
                    r["codigo_cnes"]: f"{r['nome_fantasia']} — {r['municipio']} ({r['distancia_km']:.2f} km • CNES {r['codigo_cnes']})"
                    for _, r in nearby_ubs.iterrows()
                }
                chosen_nb = st.selectbox(
                    "Inspecionar uma UBS vizinha:",
                    options=nb_cnes_opts,
                    format_func=lambda c: nb_labels[c],
                    key=f"nb_pick_{sel_cnes}",
                )
            with nb_c2:
                st.write("")
                st.write("")
                st.button(
                    "🔎 Abrir ficha da vizinha",
                    width="stretch",
                    key=f"nb_go_{sel_cnes}",
                    on_click=navigate_to,
                    args=("🏥 Consulta de UBS", None, chosen_nb),
                )

    # -------------------------------------------------------------------------
    # ABA 2: VACINAS APLICADAS & CARGA OPERACIONAL NA REDE
    # -------------------------------------------------------------------------
    with tab_vacs:
        vc1, vc2 = st.columns([1.05, 1.0], gap="large")
        with vc1:
            if not ubs_vacs.empty:
                st.plotly_chart(create_ubs_vaccines_chart(ubs_vacs, ubs_name), width="stretch")
            else:
                st.info(f"A unidade **{ubs_name}** não registrou doses no PNI em {pni_period_label}.")
        with vc2:
            st.plotly_chart(
                create_ubs_city_benchmark_chart(city_ubs, sel_cnes, city_name),
                width="stretch",
            )

        st.divider()
        st.markdown(f"#### 💉 Tabela Completa de Imunobiológicos Aplicados ({pni_period_label})")
        if not ubs_vacs.empty:
            total_v_doses = int(ubs_vacs["doses"].sum())
            tbl_v = ubs_vacs[["vacina", "doses"]].copy()
            tbl_v["pct_posto"] = (tbl_v["doses"] / max(total_v_doses, 1) * 100.0).round(2)
            tbl_v["ranking"] = range(1, len(tbl_v) + 1)
            tbl_v = tbl_v[["ranking", "vacina", "doses", "pct_posto"]].rename(
                columns={
                    "ranking": "#",
                    "vacina": "Imunobiológico (PNI)",
                    "doses": f"Doses ({pni_period_label})",
                    "pct_posto": "% do Total do Posto",
                }
            )
            st.dataframe(tbl_v, width="stretch", hide_index=True)

            csv_bytes = tbl_v.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 Baixar tabela de vacinas da UBS (.csv)",
                data=csv_bytes,
                file_name=f"vacinas_ubs_{sel_cnes}.csv",
                mime="text/csv",
            )
        else:
            st.caption("Sem registros individuais de vacinas no período para esta unidade.")

    # -------------------------------------------------------------------------
    # ABA 3: SÉRIE HISTÓRICA DO POSTO (2020–2026)
    # -------------------------------------------------------------------------
    with tab_hist:
        st.markdown(f"#### 📈 Evolução Histórica da Vacinação — {ubs_name} (2020–2026)")
        if not pni_history_exists():
            st.info(
                "Nenhuma partição histórica (ano/mês) encontrada. "
                "Execute `python scripts/build_pni_history.py` para gerar a série histórica 2020–2026."
            )
        else:
            hist_ubs_all = load_pni_hist_ubs()
            sub_hist = hist_ubs_all[hist_ubs_all["codigo_cnes"] == sel_cnes].sort_values(["ano", "mes"]).copy()

            if sub_hist.empty:
                st.warning(
                    f"Não foram encontrados registros históricos nas partições Parquet para o CNES `{sel_cnes}`."
                )
            else:
                tot_hist = int(sub_hist["doses_total"].sum())
                avg_hist = float(sub_hist["doses_total"].mean())
                pct_rot = float(sub_hist["doses_rotina"].sum()) / max(tot_hist, 1) * 100.0
                pct_camp = (
                    float(sub_hist["doses_campanha"].sum()) / max(tot_hist, 1) * 100.0
                    if "doses_campanha" in sub_hist.columns
                    else 0.0
                )
                pct_fds = float(sub_hist["doses_fim_de_semana"].sum()) / max(tot_hist, 1) * 100.0
                gest_hist = int(sub_hist["doses_gestante_puerpera"].sum())
                min_p = f"{int(sub_hist.iloc[0]['ano'])}/{int(sub_hist.iloc[0]['mes']):02d}"
                max_p = f"{int(sub_hist.iloc[-1]['ano'])}/{int(sub_hist.iloc[-1]['mes']):02d}"

                st.caption(
                    f"**{len(sub_hist)} competências** encontradas ({min_p} a {max_p}) · "
                    f"Natureza PNI: **{sub_hist.iloc[-1].get('natureza', 'SUS')}** · "
                    f"Tipo: **{sub_hist.iloc[-1].get('tipo_estabelecimento', '—')}**"
                )

                hm1, hm2, hm3 = st.columns(3)
                with hm1:
                    st.metric("Doses Acumuladas", fmt_int(tot_hist), delta=f"{len(sub_hist)} meses no histórico", delta_color="off")
                with hm2:
                    st.metric("Média Mensal", fmt_int(avg_hist), delta=f"Pico mensal: {fmt_int(sub_hist['doses_total'].max())}", delta_color="off")
                with hm3:
                    st.metric("Doses de Rotina", f"{fmt_num(pct_rot, 1)}%", delta=f"Campanha: {fmt_num(pct_camp, 1)}%", delta_color="off")
                hm4, hm5 = st.columns(2)
                with hm4:
                    st.metric("Fins de Semana (Sáb/Dom)", f"{fmt_num(pct_fds, 1)}%", delta=f"{fmt_int(sub_hist['doses_fim_de_semana'].sum())} doses", delta_color="off")
                with hm5:
                    st.metric("Gestantes / Puérperas", fmt_int(gest_hist), delta="Acumulado histórico", delta_color="off")

                st.plotly_chart(create_ubs_history_chart(sub_hist, ubs_name), width="stretch")
                st.plotly_chart(create_ubs_age_history_chart(sub_hist, ubs_name), width="stretch")

                # Evolução histórica de uma vacina específica nesta UBS (filtro Parquet por CNES)
                sub_vac_hist = load_pni_hist_vacinas_for_ubs(sel_cnes)
                if not sub_vac_hist.empty:
                    st.divider()
                    vac_rank = (
                        sub_vac_hist.groupby("vacina")["doses"].sum().sort_values(ascending=False).index.tolist()
                    )
                    sel_v_ubs = st.selectbox(
                        "Acompanhe a evolução histórica de uma vacina específica nesta UBS:",
                        options=vac_rank,
                        key=f"ubs_hist_vac_{sel_cnes}",
                    )
                    sv = sub_vac_hist[sub_vac_hist["vacina"] == sel_v_ubs].sort_values(["ano", "mes"]).copy()
                    sv["periodo"] = sv["ano"].astype(str) + "-" + sv["mes"].astype(int).astype(str).str.zfill(2)
                    import plotly.graph_objects as go

                    fig_uvh = go.Figure(
                        data=[
                            go.Bar(
                                x=sv["periodo"],
                                y=sv["doses"],
                                marker_color="#0284C7",
                                text=[f"{int(v):,}" for v in sv["doses"]],
                                textposition="outside",
                            )
                        ]
                    )
                    fig_uvh.update_layout(
                        title=f"Histórico da Vacina {sel_v_ubs} — {ubs_name}",
                        xaxis_title="Competência (Ano-Mês)",
                        yaxis_title="Doses aplicadas",
                        template="plotly_white",
                        height=330,
                        margin=dict(t=50, b=35, l=40, r=20),
                    )
                    st.plotly_chart(fig_uvh, width="stretch")

                with st.expander("📋 Ver tabela histórica completa mês a mês desta UBS"):
                    hist_tbl = sub_hist.copy()
                    hist_tbl["Competência"] = (
                        hist_tbl["ano"].astype(str) + "-" + hist_tbl["mes"].astype(int).astype(str).str.zfill(2)
                    )
                    hcols = [
                        "Competência",
                        "doses_total",
                        "doses_rotina",
                        "doses_campanha",
                        "doses_fim_de_semana",
                        "doses_0_4",
                        "doses_5_11",
                        "doses_12_17",
                        "doses_18_59",
                        "doses_60_mais",
                        "doses_gestante_puerpera",
                    ]
                    st.dataframe(
                        hist_tbl[[c for c in hcols if c in hist_tbl.columns]]
                        .sort_values("Competência", ascending=False)
                        .rename(
                            columns={
                                "doses_total": "Total",
                                "doses_rotina": "Rotina",
                                "doses_campanha": "Campanha",
                                "doses_fim_de_semana": "Fim de Sem.",
                                "doses_0_4": "0–4a",
                                "doses_5_11": "5–11a",
                                "doses_12_17": "12–17a",
                                "doses_18_59": "18–59a",
                                "doses_60_mais": "60+a",
                                "doses_gestante_puerpera": "Gest./Puérp.",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )


# =============================================================================
# PONTO DE ENTRADA PRINCIPAL
# =============================================================================
def main() -> None:
    if not processed_data_exists():
        st.error(
            "Os dados processados ainda não foram gerados. "
            "Execute `python scripts/update_data.py` no terminal para baixar os dados oficiais."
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
