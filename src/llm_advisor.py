"""Consultor estratégico de saúde pública alimentado pela API do Google Gemini.

Utiliza saídas estruturadas (Pydantic) via SDK oficial `google-genai` para
transformar indicadores demográficos (IBGE), socioeconômicos (IDHM / Alfabetização),
finanças públicas (SICONFI Saúde & Educação), infraestrutura (CNES), métricas
geoespaciais (Voronoi / Convex Hull), vigilância epidemiológica (SRAG, Dengue,
Febre Amarela, Meningocócica) e desempenho vacinal (PNI) em um plano de ação municipal.
"""

from __future__ import annotations

import json
import os
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_GEMINI_MODEL,
    MS_CRITICAL_HAB_PER_UBS,
    MS_MAX_HAB_PER_UBS,
    MS_WARNING_HAB_PER_UBS,
)
from src.geo_analysis import SpatialAnalysisResult


class AcaoRecomendada(BaseModel):
    titulo: str = Field(description="Título curto e direto da ação recomendada.")
    horizonte: Literal["Curto Prazo (0-3 meses)", "Médio Prazo (3-12 meses)", "Longo Prazo (12+ meses)"] = Field(
        description="Prazo estimado para implementação."
    )
    prioridade: Literal["Alta", "Média", "Baixa"] = Field(description="Nível de prioridade da ação.")
    descricao: str = Field(description="Detalhamento prático de como executar a ação no município.")
    justificativa_dados: str = Field(
        description="Qual número ou métrica específica do município fundamenta esta ação."
    )
    impacto_esperado: str = Field(description="Impacto esperado no fluxo vacinal ou redução de agravos.")


class PlanoAcaoMunicipal(BaseModel):
    nivel_criticidade: Literal["Baixo", "Moderado", "Alto", "Crítico"] = Field(
        description="Classificação geral de risco/gargalo na infraestrutura, fluxo vacinal e carga epidemiológica."
    )
    resumo_executivo: str = Field(
        description="Parágrafo executivo (3-5 frases) sintetizando a situação do município com base nos dados reais."
    )
    pontos_fortes: list[str] = Field(
        description="Lista de 2 a 4 pontos fortes comprovados pelos dados do município."
    )
    gargalos_identificados: list[str] = Field(
        description="Lista de 2 a 4 gargalos principais (infraestrutura, cobertura espacial, eficiência fiscal, turnos ou risco epidemiológico)."
    )
    plano_de_acao: list[AcaoRecomendada] = Field(
        description="Lista de 4 a 5 ações concretas e priorizadas para aumentar o fluxo de vacinação e reduzir doenças imunopreveníveis."
    )
    insights_benchmark: str = Field(
        description="Análise comparativa explicando o que o município pode aprender com as cidades similares de melhor desempenho."
    )


def _safe_float(val, digits: int = 2) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def _safe_int(val) -> int:
    if val is None or pd.isna(val):
        return 0
    return int(val)


def compute_state_medians(municipios_df: pd.DataFrame) -> dict[str, float | None]:
    """Medianas estaduais de referência enviadas ao Gemini (comparação município × SP)."""

    def med(col: str, digits: int, default=None):
        if col in municipios_df.columns and municipios_df[col].notna().any():
            return round(float(municipios_df[col].median()), digits)
        return default

    return {
        "doses_por_1000_hab": med("doses_por_1000_hab", 2),
        "hab_por_ubs": med("hab_por_ubs", 1),
        "investimento_saude_per_capita": med("investimento_saude_per_capita", 2),
        "investimento_educacao_per_capita": med("investimento_educacao_per_capita", 2),
        "idhm_2010": med("idhm_2010", 3),
        "srag_por_100k_hab": med("srag_por_100k_hab", 1, 0.0),
        "dengue_por_100k_hab": med("dengue_por_100k_hab", 1, 0.0),
        "pct_pop_0_4": med("pct_pop_0_4", 2),
        "pct_pop_60_mais": med("pct_pop_60_mais", 2),
        "indice_envelhecimento": med("indice_envelhecimento", 1),
        "doses_0_4_por_1000_criancas": med("doses_0_4_por_1000_criancas", 1),
        "doses_5_11_por_1000": med("doses_5_11_por_1000", 1),
        "doses_12_17_por_1000": med("doses_12_17_por_1000", 1),
        "doses_18_59_por_1000": med("doses_18_59_por_1000", 1),
        "doses_60_mais_por_1000_idosos": med("doses_60_mais_por_1000_idosos", 1),
    }


def build_city_context_payload(
    city_row: pd.Series,
    spatial: SpatialAnalysisResult,
    peers_df: pd.DataFrame,
    top_vaccines_df: pd.DataFrame,
    state_medians: dict[str, float],
    pni_period_label: str,
) -> dict:
    """Monta um payload JSON estruturado e fiel aos dados para o prompt do Gemini."""
    peers_summary = []
    if not peers_df.empty:
        for _, p in peers_df.iterrows():
            peers_summary.append(
                {
                    "municipio": str(p["municipio"]),
                    "similaridade_pct": _safe_float(p.get("similaridade_pct"), 1),
                    "populacao_2026": _safe_int(p.get("populacao_estimada_2026")),
                    "idhm_2010": _safe_float(p.get("idhm_2010"), 3),
                    "investimento_saude_per_capita_brl": _safe_float(p.get("investimento_saude_per_capita"), 2),
                    "total_ubs": _safe_int(p.get("total_ubs_cnes")),
                    "ubs_noturnas": _safe_int(p.get("ubs_turno_noturno")),
                    "hab_por_ubs": _safe_float(p.get("hab_por_ubs"), 1),
                    "doses_por_1000_hab": _safe_float(p.get("doses_por_1000_hab"), 2),
                    "srag_por_100k_hab": _safe_float(p.get("srag_por_100k_hab"), 1),
                    "dengue_por_100k_hab": _safe_float(p.get("dengue_por_100k_hab"), 1),
                }
            )

    top_vacs = []
    if not top_vaccines_df.empty:
        for _, v in top_vaccines_df.head(8).iterrows():
            top_vacs.append({"vacina": str(v["vacina"]), "doses": _safe_int(v["doses"])})

    return {
        "municipio": str(city_row["municipio"]),
        "porte_populacional": str(city_row.get("porte_populacional", "")),
        "regiao_imediata": str(city_row.get("regiao_imediata", "")),
        "regiao_intermediaria": str(city_row.get("regiao_intermediaria", "")),
        "periodo_pni": pni_period_label,
        "indice_prioridade_vacinal_ipv": {
            "ipv_score_0_a_100": _safe_float(city_row.get("ipv_score"), 1),
            "faixa_prioridade": str(city_row.get("ipv_faixa", "")),
            "ranking_urgencia_sp_de_645": _safe_int(city_row.get("ipv_ranking_sp")),
            "principal_gargalo": str(city_row.get("principal_gargalo", "")),
            "subscore_infraestrutura_ubs": _safe_float(city_row.get("score_infraestrutura"), 1),
            "subscore_fluxo_vacinal_e_evasao": _safe_float(city_row.get("score_fluxo_vacinal"), 1),
            "subscore_risco_epidemiologico": _safe_float(city_row.get("score_epidemiologico"), 1),
            "subscore_vulnerabilidade_sociofiscal": _safe_float(city_row.get("score_sociofiscal"), 1),
        },
        "demografia_e_socioeconomico": {
            "populacao_censo_2022": _safe_int(city_row.get("populacao_censo_2022")),
            "populacao_estimada_2026": _safe_int(city_row.get("populacao_estimada_2026")),
            "area_km2": _safe_float(city_row.get("area_km2"), 2),
            "densidade_demografica_2026_hab_km2": _safe_float(city_row.get("densidade_demografica_2026"), 2),
            "pib_per_capita_2023_brl": _safe_float(city_row.get("pib_per_capita_2023"), 2),
            "idhm_censo_2010": _safe_float(city_row.get("idhm_2010"), 3),
            "taxa_alfabetizacao_censo_2022_pct": _safe_float(city_row.get("taxa_alfabetizacao_2022"), 2),
        },
        "piramide_etaria_ibge_2022_e_ritmo_alvo": {
            "pop_0_4_anos_2026": _safe_int(city_row.get("pop_0_4_2026")),
            "pop_5_11_anos_2026": _safe_int(city_row.get("pop_5_11_2026")),
            "pop_12_17_anos_2026": _safe_int(city_row.get("pop_12_17_2026")),
            "pop_18_59_anos_2026": _safe_int(city_row.get("pop_18_59_2026")),
            "pop_60_mais_anos_2026": _safe_int(city_row.get("pop_60_mais_2026")),
            "pct_pop_0_4": _safe_float(city_row.get("pct_pop_0_4"), 2),
            "pct_pop_60_mais": _safe_float(city_row.get("pct_pop_60_mais"), 2),
            "indice_envelhecimento_idosos_por_100_jovens": _safe_float(city_row.get("indice_envelhecimento"), 1),
            "doses_0_4_por_1000_criancas": _safe_float(city_row.get("doses_0_4_por_1000_criancas"), 1),
            "doses_5_11_por_1000": _safe_float(city_row.get("doses_5_11_por_1000"), 1),
            "doses_12_17_por_1000": _safe_float(city_row.get("doses_12_17_por_1000"), 1),
            "doses_18_59_por_1000": _safe_float(city_row.get("doses_18_59_por_1000"), 1),
            "doses_60_mais_por_1000_idosos": _safe_float(city_row.get("doses_60_mais_por_1000_idosos"), 1),
        },
        "financas_publicas_siconfi": {
            "ano_referencia": _safe_int(city_row.get("ano_siconfi")) or None,
            "investimento_saude_per_capita_brl": _safe_float(city_row.get("investimento_saude_per_capita"), 2),
            "investimento_atencao_basica_per_capita_brl": _safe_float(
                city_row.get("investimento_atencao_basica_per_capita"), 2
            ),
            "investimento_educacao_per_capita_brl": _safe_float(city_row.get("investimento_educacao_per_capita"), 2),
            "pct_orcamento_saude": _safe_float(city_row.get("pct_orcamento_saude"), 1),
            "pct_orcamento_educacao": _safe_float(city_row.get("pct_orcamento_educacao"), 1),
        },
        "infraestrutura_cnes": {
            "total_ubs_sus": _safe_int(city_row.get("total_ubs_cnes")),
            "ubs_georreferenciadas_no_territorio": spatial.ubs_inside_count,
            "ubs_turno_noturno_ou_24h": _safe_int(city_row.get("ubs_turno_noturno")),
            "pct_ubs_noturnas": _safe_float(city_row.get("pct_ubs_noturnas"), 1),
            "habitantes_por_ubs": _safe_float(spatial.hab_per_ubs, 1),
            "referencia_ms_max_hab_por_ubs": MS_MAX_HAB_PER_UBS,
        },
        "metricas_geoespaciais_sirgas2000": {
            "area_municipio_km2": round(spatial.city_area_km2, 2),
            "area_fecho_convexo_km2": _safe_float(spatial.convex_hull_area_km2, 2),
            "cobertura_territorial_fecho_convexo_pct": _safe_float(spatial.convex_hull_coverage_pct, 1),
            "voronoi_area_media_celula_km2": _safe_float(spatial.voronoi_mean_area_km2, 2),
            "voronoi_area_max_celula_km2": _safe_float(spatial.voronoi_max_area_km2, 2),
            "voronoi_coeficiente_variacao_desigualdade": _safe_float(spatial.voronoi_cv, 2),
            "distancia_media_entre_ubs_vizinhas_km": _safe_float(spatial.avg_nearest_ubs_dist_km, 2),
            "distancia_maxima_territorio_ate_ubs_km": _safe_float(spatial.max_territory_dist_to_ubs_km, 2),
        },
        "desempenho_pni": {
            "doses_aplicadas_no_municipio": _safe_int(city_row.get("doses_aplicadas_mes")),
            "doses_recebidas_por_residentes": _safe_int(city_row.get("doses_residentes_mes")),
            "saldo_fluxo_doses_local_menos_residentes": _safe_int(city_row.get("saldo_fluxo_doses")),
            "doses_por_1000_hab": _safe_float(city_row.get("doses_por_1000_hab"), 2),
            "doses_residentes_por_1000_hab": _safe_float(city_row.get("doses_residentes_por_1000_hab"), 2),
            "estabelecimentos_vacinando_no_mes": _safe_int(city_row.get("estabelecimentos_vacinando")),
            "doses_por_estabelecimento_ativo": _safe_float(city_row.get("doses_por_ubs_ativa"), 1),
            "pct_doses_rotina": _safe_float(city_row.get("pct_doses_rotina"), 1),
            "doses_campanha_mes": _safe_int(city_row.get("doses_campanha_mes")),
            "ranking_sp_doses_por_1000_hab_de_645": _safe_int(city_row.get("ranking_sp_fluxo")),
            "principais_vacinas": top_vacs,
        },
        "vigilancia_epidemiologica_imunopreveniveis": {
            "srag_2026_total": _safe_int(city_row.get("srag_total_2026")),
            "srag_2026_influenza": _safe_int(city_row.get("srag_influenza_2026")),
            "srag_2026_covid": _safe_int(city_row.get("srag_covid_2026")),
            "srag_2026_vsr": _safe_int(city_row.get("srag_vsr_2026")),
            "srag_2026_obitos": _safe_int(city_row.get("srag_obitos_2026")),
            "srag_2026_por_100k_hab": _safe_float(city_row.get("srag_por_100k_hab"), 1),
            "dengue_2026_casos": _safe_int(city_row.get("dengue_casos_2026")),
            "dengue_2026_obitos": _safe_int(city_row.get("dengue_obitos_2026")),
            "dengue_2026_por_100k_hab": _safe_float(city_row.get("dengue_por_100k_hab"), 1),
            "febre_amarela_2024_2026_humanos": _safe_int(city_row.get("febre_amarela_humanos_24_26")),
            "febre_amarela_2024_2026_epizootias_primatas": _safe_int(city_row.get("febre_amarela_epizootias_24_26")),
            "meningococica_2025_casos": _safe_int(city_row.get("meningococica_casos_2025")),
            "meningite_nao_meningo_2025_casos": _safe_int(city_row.get("meningite_nao_meningo_casos_2025")),
            "hepatite_b_2024_taxa_100k_hab": _safe_float(city_row.get("hepatite_b_taxa_100k_2024"), 2),
            "tuberculose_bcg_2024_taxa_100k_hab": _safe_float(city_row.get("tuberculose_taxa_100k_2024"), 2),
            "sarampo_2025_casos": _safe_int(city_row.get("sarampo_casos_2025")),
            "difteria_2025_casos": _safe_int(city_row.get("difteria_casos_2025")),
            "tetano_acidental_2025_casos": _safe_int(city_row.get("tetano_acidental_casos_2025")),
            "tetano_neonatal_2025_casos": _safe_int(city_row.get("tetano_neonatal_casos_2025")),
            "rubeola_2025_casos": _safe_int(city_row.get("rubeola_casos_2025")),
            "raiva_humana_2025_casos": _safe_int(city_row.get("raiva_humana_casos_2025")),
        },
        "carga_operacional_por_ubs": {
            "top_3_ubs_mais_demandadas": [
                {
                    "ubs": str(u["nome_fantasia"]),
                    "bairro": str(u.get("bairro", "")),
                    "doses_mes": _safe_int(u.get("doses_aplicadas_mes")),
                    "turno_noturno": bool(u.get("atende_noite", False)),
                }
                for _, u in spatial.ubs_inside_gdf.nlargest(3, "doses_aplicadas_mes").iterrows()
            ]
            if not spatial.ubs_inside_gdf.empty and "doses_aplicadas_mes" in spatial.ubs_inside_gdf.columns
            else [],
            "ubs_sem_doses_registradas_no_mes": int(
                (spatial.ubs_inside_gdf["doses_aplicadas_mes"] == 0).sum()
            )
            if not spatial.ubs_inside_gdf.empty and "doses_aplicadas_mes" in spatial.ubs_inside_gdf.columns
            else 0,
        },
        "referencias_estado_sp": state_medians,
        "cidades_similares_benchmark": peers_summary,
    }


def generate_gemini_action_plan(
    payload: dict,
    api_key: str | None = None,
    model_name: str | None = None,
) -> PlanoAcaoMunicipal:
    """Chama a API do Google Gemini com structured output (Pydantic) para gerar o plano de ação."""
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY não configurada. Informe sua chave na barra lateral ou no arquivo .env."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=resolved_key)
    selected_model = model_name or DEFAULT_GEMINI_MODEL

    system_instruction = (
        "Você é um consultor sênior em Saúde Pública, Economia da Saúde (SUS/SICONFI), Vigilância Epidemiológica "
        "e Geoprocessamento Urbano no Estado de São Paulo. "
        "Sua tarefa é analisar os indicadores reais de um município paulista e produzir um "
        "diagnóstico objetivo e um plano de ação prático para aumentar o fluxo de vacinação e conter doenças imunopreveníveis.\n"
        "Regras obrigatórias:\n"
        "1. Baseie TODAS as conclusões estritamente nos números fornecidos no JSON de entrada — nunca invente estatísticas.\n"
        "2. Avalie eficiência fiscal: compare investimento em Saúde (e Atenção Básica) per capita com o ritmo vacinal "
        "e com os pares similares para diferenciar subfinanciamento de ineficiência operacional/alocativa.\n"
        "3. Considere contexto educacional/social (IDHM, alfabetização, investimento em Educação): sugira estratégias "
        "como Programa Saúde na Escola (PSE) e comunicação ativa quando apropriado.\n"
        "4. Integre vigilância epidemiológica: se houver alta incidência de SRAG (Influenza/COVID/VSR), Dengue, casos "
        "ou epizootias de Febre Amarela, ou Doença Meningocócica, priorize ações direcionadas a esses imunobiológicos.\n"
        "5. Interprete métricas espaciais (Fecho Convexo %, Voronoi CV, distância máxima em km, turno noturno/24h) "
        "e porte populacional (em grandes centros >100k hab., hab/UBS tende a ser maior porque UBS abrigam múltiplas equipes eSF).\n"
        "6. Escreva em português brasileiro claro, técnico e direto, adequado para Secretários Municipais de Saúde."
    )

    user_prompt = (
        "Analise os dados oficiais abaixo (IBGE, SICONFI, CNES, PNI e Vigilância Epidemiológica) "
        "e gere o diagnóstico e o plano de ação estruturado:\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )

    response = client.models.generate_content(
        model=selected_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=PlanoAcaoMunicipal,
            temperature=0.3,
        ),
    )

    if getattr(response, "parsed", None) is not None:
        return response.parsed

    return PlanoAcaoMunicipal.model_validate_json(response.text)


def format_plan_as_markdown(city_name: str, plan: PlanoAcaoMunicipal, payload: dict) -> str:
    """Exporta o plano de ação gerado pelo Gemini em Markdown limpo para download."""
    lines = [
        f"# Plano de Ação de Vacinação — {city_name} (SP)",
        f"**Nível de Criticidade:** {plan.nivel_criticidade}",
        "",
        "## Resumo Executivo",
        plan.resumo_executivo,
        "",
        "## Pontos Fortes",
        *[f"- {p}" for p in plan.pontos_fortes],
        "",
        "## Gargalos Identificados",
        *[f"- {g}" for g in plan.gargalos_identificados],
        "",
        "## Plano de Ação Priorizado",
    ]
    for idx, acao in enumerate(plan.plano_de_acao, 1):
        lines.extend(
            [
                f"### {idx}. {acao.titulo} ({acao.prioridade} | {acao.horizonte})",
                f"- **Ação:** {acao.descricao}",
                f"- **Base nos dados:** {acao.justificativa_dados}",
                f"- **Impacto esperado:** {acao.impacto_esperado}",
                "",
            ]
        )
    lines.extend(
        [
            "## Insights do Benchmark (Cidades Similares)",
            plan.insights_benchmark,
            "",
            "---",
            f"*Relatório gerado com base em dados oficiais (IBGE, SICONFI, CNES, PNI {payload.get('periodo_pni', '')} e SIVEP/SINAN).*",
        ]
    )
    return "\n".join(lines)


def build_deterministic_alerts(
    city_row: pd.Series,
    spatial: SpatialAnalysisResult,
    state_medians: dict[str, float],
) -> list[tuple[str, str]]:
    """Gera alertas diagnósticos objetivos (determinísticos) baseados nos dados — funciona mesmo sem API key."""
    alerts: list[tuple[str, str]] = []

    hab_ubs = spatial.hab_per_ubs
    if spatial.ubs_total_cnes == 0:
        alerts.append(("error", "Nenhuma UBS/Posto de Saúde ativo no SUS encontrado no CNES para este município."))
    elif hab_ubs is not None:
        if hab_ubs >= MS_CRITICAL_HAB_PER_UBS:
            alerts.append(
                (
                    "error",
                    f"Alta pressão por unidade: **{hab_ubs:,.0f} hab./UBS** (acima de {MS_CRITICAL_HAB_PER_UBS:,}). Em grandes centros, verificar capacidade de equipes eSF e horário estendido.",
                )
            )
        elif hab_ubs >= MS_MAX_HAB_PER_UBS:
            alerts.append(
                (
                    "warning",
                    f"Capacidade pressionada: **{hab_ubs:,.0f} hab./UBS** (acima do parâmetro de {MS_MAX_HAB_PER_UBS:,} hab./UBS do MS).",
                )
            )
        elif hab_ubs >= MS_WARNING_HAB_PER_UBS:
            alerts.append(
                (
                    "info",
                    f"Atenção moderada: **{hab_ubs:,.0f} hab./UBS** — monitorar filas em campanhas de pico.",
                )
            )
        else:
            alerts.append(
                (
                    "success",
                    f"Boa proporção de infraestrutura: **{hab_ubs:,.0f} hab./UBS** (abaixo de {MS_WARNING_HAB_PER_UBS:,} hab./UBS).",
                )
            )

    if spatial.ubs_total_cnes > 0 and spatial.ubs_night_shift_count == 0:
        alerts.append(
            (
                "warning",
                "Nenhuma UBS com **turno noturno ou 24h** cadastrada no CNES — ampliar o horário de 1 ou mais unidades aumenta o alcance à população trabalhadora.",
            )
        )

    if spatial.convex_hull_coverage_pct is not None and spatial.convex_hull_coverage_pct < 10.0 and spatial.city_area_km2 > 100:
        alerts.append(
            (
                "warning",
                f"Alta concentração territorial: o Fecho Convexo cobre apenas **{spatial.convex_hull_coverage_pct:.1f}%** dos {spatial.city_area_km2:,.0f} km² do município — unidades móveis são indicadas para áreas rurais/periféricas.",
            )
        )

    # Eficiência fiscal (Saúde per capita vs Ritmo vacinal)
    rate = float(city_row.get("doses_por_1000_hab", 0) or 0)
    med_rate = state_medians.get("doses_por_1000_hab", 43.9)
    saude_pc = city_row.get("investimento_saude_per_capita")
    med_saude = state_medians.get("investimento_saude_per_capita")
    if pd.notna(saude_pc) and med_saude:
        if float(saude_pc) >= med_saude and rate < med_rate * 0.85:
            alerts.append(
                (
                    "warning",
                    f"Possível gap de eficiência: o investimento em Saúde (**R$ {float(saude_pc):,.0f}/hab.**) está acima da mediana estadual (R$ {med_saude:,.0f}), mas o ritmo vacinal (**{rate:.1f} doses/1.000 hab.**) está abaixo da mediana ({med_rate:.1f}).",
                )
            )
        elif float(saude_pc) < med_saude * 0.8 and rate < med_rate * 0.85:
            alerts.append(
                (
                    "warning",
                    f"Subfinanciamento relativo: Saúde per capita (**R$ {float(saude_pc):,.0f}/hab.**) e ritmo vacinal (**{rate:.1f}/1.000 hab.**) abaixo da mediana estadual.",
                )
            )

    # Alertas epidemiológicos de doenças imunopreveníveis
    fa_hum = _safe_int(city_row.get("febre_amarela_humanos_24_26"))
    fa_epi = _safe_int(city_row.get("febre_amarela_epizootias_24_26"))
    if fa_hum > 0 or fa_epi > 0:
        alerts.append(
            (
                "error",
                f"Alerta de **Febre Amarela** (2024–2026): {fa_hum} caso(s) humano(s) e {fa_epi} epizootia(s) em primatas — reforçar busca ativa da vacina VFA em áreas de mata/rurais.",
            )
        )

    meningo = _safe_int(city_row.get("meningococica_casos_2025"))
    if meningo >= 3:
        alerts.append(
            (
                "warning",
                f"Atenção epidemiológica: **{meningo} casos de Doença Meningocócica** (RIPSA 2025) — reforçar cobertura de MenC / MenACWY.",
            )
        )

    srag_rate = float(city_row.get("srag_por_100k_hab", 0) or 0)
    med_srag = state_medians.get("srag_por_100k_hab", 0)
    if med_srag > 0 and srag_rate > med_srag * 1.5 and _safe_int(city_row.get("srag_total_2026")) >= 10:
        alerts.append(
            (
                "warning",
                f"Incidência elevada de **SRAG 2026** (**{srag_rate:.1f}/100 mil hab.** vs. mediana SP de {med_srag:.1f}) — priorizar vacinação contra Influenza, COVID-19 e VSR.",
            )
        )

    # Alertas por faixa etária (PNI × Pirâmide Etária IBGE Censo 2022)
    r_0_4 = city_row.get("doses_0_4_por_1000_criancas")
    med_0_4 = state_medians.get("doses_0_4_por_1000_criancas")
    if pd.notna(r_0_4) and med_0_4 and float(r_0_4) < float(med_0_4) * 0.70:
        alerts.append(
            (
                "warning",
                f"Defasagem na **vacinação infantil (0–4 anos)**: **{float(r_0_4):.1f} doses/1.000 crianças** "
                f"(mais de 30% abaixo da mediana SP de {float(med_0_4):.1f}) — reforçar busca ativa de caderneta infantil e creches.",
            )
        )

    r_60 = city_row.get("doses_60_mais_por_1000_idosos")
    med_60 = state_medians.get("doses_60_mais_por_1000_idosos")
    if pd.notna(r_60) and med_60 and float(r_60) < float(med_60) * 0.65:
        alerts.append(
            (
                "warning",
                f"Baixo ritmo vacinal em **idosos (60+ anos)**: **{float(r_60):.1f} doses/1.000 idosos** "
                f"(vs. mediana SP de {float(med_60):.1f}) — avaliar vacinação domiciliar e integração com grupos de hiperdia/ESF.",
            )
        )

    return alerts
