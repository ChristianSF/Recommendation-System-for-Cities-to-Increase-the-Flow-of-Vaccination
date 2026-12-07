"""Página 1 — Início & Metodologia."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.common import fmt_int, navigate_to
from src.visualizations import create_methodology_demo_figure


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
