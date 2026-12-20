"""Página 5 — Capital SP (96 distritos, E2SFCA, LISA distrital e MCLP)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.data_loader import (
    capital_data_exists,
    capital_demand_exists,
    capital_voronoi_exists,
    load_capital_demand,
    load_capital_districts,
    load_capital_districts_geo,
    load_capital_moran_lisa,
    load_capital_ubs,
    load_capital_voronoi_geo,
    load_metadata,
    load_sp_geometries,
)
from src.location_allocation import attach_district, plan_extended_hours, plan_new_sites
from src.ui.common import fmt_int, fmt_num
from src.visualizations import (
    create_capital_districts_folium_map,
    create_capital_overload_scatter,
    create_capital_voronoi_folium_map,
    create_capital_zones_chart,
    create_lisa_cluster_map,
    create_mclp_curve_chart,
    create_mclp_folium_map,
    create_moran_scatter_plot,
    create_ubs_vaccines_chart,
    create_ubs_workload_chart,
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
            "Execute `python scripts/capital/build_capital_districts.py` no terminal."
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
                st.info("Execute `python scripts/capital/build_capital_location_allocation.py` para gerar a base de demanda por setor censitário.")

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
