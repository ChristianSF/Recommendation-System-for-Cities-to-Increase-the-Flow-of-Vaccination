"""Página 2 — Panorama Estadual (645 municípios, IPV, LISA e correlações)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import load_sp_moran_lisa
from src.priority_index import BASE_WEIGHTS, POP_TIER_ORDER, ipv_weight_sensitivity
from src.ui.common import fmt_brl, fmt_int, navigate_to
from src.visualizations import (
    create_ans_sus_comparison_chart,
    create_correlation_heatmap,
    create_ipv_rank_uncertainty_chart,
    create_lisa_cluster_map,
    create_moran_scatter_plot,
    create_sp_choropleth_map,
)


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
