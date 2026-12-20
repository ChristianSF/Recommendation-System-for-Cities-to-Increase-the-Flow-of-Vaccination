"""Página 3 — Análise Municipal Detalhada (Voronoi, UBS, SICONFI, 15 VPDs, pirâmide etária e Gemini)."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.data_loader import (
    ibge_pyramid_exists,
    load_ibge_age_pyramid,
    load_pni_hist_municipios,
    load_pni_hist_ubs,
    load_pni_hist_vacinas_mun,
    pni_history_exists,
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
from src.similarity import find_similar_cities
from src.ui.common import fmt_brl, fmt_int, fmt_num, navigate_to
from src.visualizations import (
    create_age_pyramid_chart,
    create_age_vaccination_rate_chart,
    create_city_age_history_chart,
    create_city_folium_map,
    create_city_history_timeline_chart,
    create_efficiency_quadrant_chart,
    create_epidemiological_comparison_chart,
    create_ipv_pillars_chart,
    create_peer_comparison_chart,
    create_ubs_history_chart,
    create_ubs_vaccines_chart,
    create_ubs_workload_chart,
    create_vaccines_chart,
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
                "Execute `python scripts/etl/build_pni_history.py` para gerar o histórico particionado 2020–2026."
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
                "Execute `python scripts/etl/enrich_ibge_age.py`."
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
