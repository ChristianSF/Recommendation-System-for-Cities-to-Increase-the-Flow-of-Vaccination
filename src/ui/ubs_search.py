"""Página 4 — Consulta de UBS (busca, ficha CNES, entorno e histórico por posto)."""

from __future__ import annotations

import html
import unicodedata

import numpy as np
import pandas as pd
import streamlit as st
from shapely.geometry import Point
from streamlit_folium import st_folium

from src.data_loader import (
    capital_data_exists,
    capital_voronoi_exists,
    load_capital_ubs,
    load_capital_voronoi_geo,
    load_mclp_extended_hours_priority,
    load_pni_hist_ubs,
    load_pni_hist_vacinas_for_ubs,
    pni_history_exists,
)
from src.ui.common import clean_text, fmt_int, fmt_num, navigate_to
from src.visualizations import (
    create_ubs_age_history_chart,
    create_ubs_city_benchmark_chart,
    create_ubs_detail_folium_map,
    create_ubs_history_chart,
    create_ubs_vaccines_chart,
)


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

        tipo_safe = html.escape(clean_text(sel_row.get("tipo_unidade"), "UBS"))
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
                logr = clean_text(sel_row.get("logradouro"), "")
                num = clean_text(sel_row.get("numero"), "")
                endereco_full = f"{logr}, {num}".strip(", ") if (logr or num) else "Não informado"
                bairro = clean_text(sel_row.get("bairro"), "Não informado")
                cep_fmt = _format_cep(sel_row.get("cep"))
                telefone = clean_text(sel_row.get("telefone"), "Não informado")
                turno_desc = clean_text(sel_row.get("turno_atendimento"), "Não informado")
                tipo_unidade_txt = clean_text(sel_row.get("tipo_unidade"), "Não informado")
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
                "Execute `python scripts/etl/build_pni_history.py` para gerar a série histórica 2020–2026."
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
