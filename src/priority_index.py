"""Cálculo do Índice de Prioridade Vacinal (IPV — 0 a 100) para os 645 municípios de SP.

O IPV combina 4 pilares complementares (percentis padronizados de 0 a 100,
onde valores maiores indicam MAIOR urgência de investimento e intervenção):

1. Infraestrutura & Acesso (25%):
   - Pressão de hab./UBS normalizada dentro da faixa populacional do município
     (evita distorção entre metrópoles >100k e microcidades <20k);
   - Baixa oferta de turno estendido (noturno/24h);
   - Proporção de UBS cadastradas sem registro de doses no período.
2. Defasagem de Fluxo Vacinal (30%):
   - Baixo ritmo de doses aplicadas por 1.000 habitantes (PNI);
   - Evasão de moradores (saldo negativo entre doses locais e doses de residentes).
3. Risco Epidemiológico de Doenças Imunopreveníveis (25%):
   - Incidência de SRAG 2026 (Influenza/COVID/VSR), Dengue 2026, Tuberculose (BCG),
     Hepatite B, Meningites (meningocócica e não meningocócica) e alerta de Febre Amarela.
4. Vulnerabilidade Sociofiscal (20%):
   - Menor investimento em Saúde per capita (SICONFI) dentro da faixa populacional;
   - Menor IDHM e menor taxa de alfabetização (Censo 2022).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POP_TIER_ORDER = [
    "Pequeno (< 20 mil)",
    "Médio-pequeno (20k–50k)",
    "Médio (50k–100k)",
    "Grande (> 100 mil)",
]


def assign_population_tier(pop_series: pd.Series) -> pd.Series:
    """Classifica municípios em 4 faixas de porte populacional."""
    bins = [-1, 20_000, 50_000, 100_000, float("inf")]
    return pd.cut(pop_series.astype(float), bins=bins, labels=POP_TIER_ORDER).astype(str)


def _pct_rank(series: pd.Series, higher_is_worse: bool = True) -> pd.Series:
    """Converte série numérica em percentil 0–100 (NaN recebe mediana 50)."""
    s = pd.to_numeric(series, errors="coerce")
    ranks = s.rank(pct=True, method="average") * 100.0
    if not higher_is_worse:
        ranks = 100.0 - ranks
    return ranks.fillna(50.0)


def _pct_rank_within_group(df: pd.DataFrame, col: str, group_col: str, higher_is_worse: bool = True) -> pd.Series:
    """Percentil 0–100 calculado dentro de cada faixa populacional."""
    out = pd.Series(50.0, index=df.index, dtype=float)
    for _, idx in df.groupby(group_col).groups.items():
        s = pd.to_numeric(df.loc[idx, col], errors="coerce")
        if s.notna().sum() <= 1:
            out.loc[idx] = 50.0
            continue
        r = s.rank(pct=True, method="average") * 100.0
        if not higher_is_worse:
            r = 100.0 - r
        out.loc[idx] = r.fillna(50.0)
    return out


def compute_priority_index(municipios_df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona `porte_populacional`, sub-scores dos 4 pilares e `ipv_score` (0–100) ao DataFrame."""
    df = municipios_df.copy()
    pop = pd.to_numeric(df["populacao_estimada_2026"], errors="coerce").clip(lower=1)
    df["porte_populacional"] = assign_population_tier(pop)

    # 1. Pilar Infraestrutura & Acesso (25%)
    # Cidades com 0 UBS recebem penalidade máxima (100) em pressão por UBS
    hab_ubs = pd.to_numeric(df["hab_por_ubs"], errors="coerce")
    r_hab_ubs = _pct_rank_within_group(df, "hab_por_ubs", "porte_populacional", higher_is_worse=True)
    r_hab_ubs = np.where(df["total_ubs_cnes"] == 0, 100.0, r_hab_ubs)

    r_no_night = _pct_rank(df["pct_ubs_noturnas"], higher_is_worse=False)
    # Proporção de UBS sem vacinação ativa (quando total_ubs_cnes > 0)
    estab_vac = pd.to_numeric(df.get("estabelecimentos_vacinando", 0), errors="coerce").fillna(0)
    total_ubs = pd.to_numeric(df["total_ubs_cnes"], errors="coerce").clip(lower=1)
    ratio_inativa = (1.0 - (estab_vac / total_ubs).clip(upper=1.0)).clip(lower=0.0)
    r_inativa = _pct_rank(ratio_inativa, higher_is_worse=True)

    df["score_infraestrutura"] = (0.55 * r_hab_ubs + 0.30 * r_no_night + 0.15 * r_inativa).round(1)

    # 2. Pilar Defasagem de Fluxo Vacinal (30%)
    r_low_pace = _pct_rank(df["doses_por_1000_hab"], higher_is_worse=False)
    evasao_relativa = -(pd.to_numeric(df["saldo_fluxo_doses"], errors="coerce").fillna(0) / pop)
    r_evasao = _pct_rank(evasao_relativa, higher_is_worse=True)

    df["score_fluxo_vacinal"] = (0.65 * r_low_pace + 0.35 * r_evasao).round(1)

    # 3. Pilar Risco Epidemiológico — Doenças Imunopreveníveis (25%)
    r_srag = _pct_rank(df.get("srag_por_100k_hab", pd.Series(0, index=df.index)), higher_is_worse=True)
    r_dengue = _pct_rank(df.get("dengue_por_100k_hab", pd.Series(0, index=df.index)), higher_is_worse=True)
    r_tb = _pct_rank(df.get("tuberculose_taxa_100k_2024", pd.Series(0, index=df.index)), higher_is_worse=True)

    meningo_total = (
        pd.to_numeric(df.get("meningococica_casos_2025", 0), errors="coerce").fillna(0)
        + pd.to_numeric(df.get("meningite_nao_meningo_casos_2025", 0), errors="coerce").fillna(0)
    )
    meningo_rate = meningo_total / pop * 100_000.0
    r_meningo_hepb = 0.5 * _pct_rank(meningo_rate, higher_is_worse=True) + 0.5 * _pct_rank(
        df.get("hepatite_b_taxa_100k_2024", pd.Series(0, index=df.index)), higher_is_worse=True
    )

    fa_alerta = (
        (pd.to_numeric(df.get("febre_amarela_humanos_24_26", 0), errors="coerce").fillna(0) > 0)
        | (pd.to_numeric(df.get("febre_amarela_epizootias_24_26", 0), errors="coerce").fillna(0) > 0)
    ).astype(float) * 100.0

    df["score_epidemiologico"] = (
        0.35 * r_srag + 0.25 * r_dengue + 0.15 * r_tb + 0.15 * r_meningo_hepb + 0.10 * fa_alerta
    ).round(1)

    # 4. Pilar Vulnerabilidade Sociofiscal (20%)
    r_low_saude = _pct_rank_within_group(
        df, "investimento_saude_per_capita", "porte_populacional", higher_is_worse=False
    )
    r_low_idhm = _pct_rank(df.get("idhm_2010", pd.Series(np.nan, index=df.index)), higher_is_worse=False)
    r_low_alfab = _pct_rank(df.get("taxa_alfabetizacao_2022", pd.Series(np.nan, index=df.index)), higher_is_worse=False)

    df["score_sociofiscal"] = (0.50 * r_low_saude + 0.25 * r_low_idhm + 0.25 * r_low_alfab).round(1)

    # Índice Composto Final (IPV 0–100)
    df["ipv_score"] = (
        0.25 * df["score_infraestrutura"]
        + 0.30 * df["score_fluxo_vacinal"]
        + 0.25 * df["score_epidemiologico"]
        + 0.20 * df["score_sociofiscal"]
    ).round(1)

    df["ipv_faixa"] = pd.cut(
        df["ipv_score"],
        bins=[-1, 40, 55, 70, 101],
        labels=["Controlada", "Moderada", "Alta", "Crítica"],
    ).astype(str)

    df["ipv_ranking_sp"] = df["ipv_score"].rank(ascending=False, method="min").astype(int)

    # Identifica o principal gargalo de cada município (maior sub-score)
    pillar_labels = {
        "score_infraestrutura": "Infraestrutura / UBS",
        "score_fluxo_vacinal": "Ritmo Vacinal / Evasão",
        "score_epidemiologico": "Risco Epidemiológico",
        "score_sociofiscal": "Vulnerabilidade Sociofiscal",
    }
    pillar_cols = list(pillar_labels.keys())
    df["principal_gargalo"] = df[pillar_cols].idxmax(axis=1).map(pillar_labels)

    return df


# ---------------------------------------------------------------------------
# Análise de Sensibilidade dos Pesos do IPV (OECD/JRC, 2008 — Handbook on
# Constructing Composite Indicators, passos 7–8: incerteza e sensibilidade)
# ---------------------------------------------------------------------------

PILLAR_COLS = ["score_infraestrutura", "score_fluxo_vacinal", "score_epidemiologico", "score_sociofiscal"]
PILLAR_LABELS = {
    "score_infraestrutura": "Infraestrutura / UBS",
    "score_fluxo_vacinal": "Ritmo Vacinal / Evasão",
    "score_epidemiologico": "Risco Epidemiológico",
    "score_sociofiscal": "Vulnerabilidade Sociofiscal",
}
BASE_WEIGHTS = np.array([0.25, 0.30, 0.25, 0.20])


def _rank_desc(scores: np.ndarray) -> np.ndarray:
    """Ranking (1 = maior prioridade) por coluna de uma matriz (n_municípios × n_cenários)."""
    return pd.DataFrame(scores).rank(ascending=False, method="min", axis=0).to_numpy()


def _spearman_vs_base(ranks: np.ndarray, base_rank: np.ndarray) -> np.ndarray:
    """Correlação de Spearman entre o ranking-base e cada cenário (rankings já calculados)."""
    rb = base_rank - base_rank.mean()
    rs = ranks - ranks.mean(axis=0, keepdims=True)
    num = (rs * rb[:, None]).sum(axis=0)
    den = np.sqrt((rs**2).sum(axis=0) * (rb**2).sum())
    return num / den


def _topk_overlap(ranks: np.ndarray, base_rank: np.ndarray, k: int) -> np.ndarray:
    """Fração do Top-k original que permanece no Top-k de cada cenário."""
    base_top = base_rank <= k
    return ((ranks <= k) & base_top[:, None]).sum(axis=0) / max(base_top.sum(), 1)


def ipv_weight_sensitivity(
    df: pd.DataFrame,
    n_sim: int = 2000,
    concentration: float = 20.0,
    top_k: int = 20,
    seed: int = 42,
) -> dict:
    """Avalia a robustez do ranking do IPV a perturbações nos pesos dos 4 pilares.

    Três análises complementares (OECD/JRC, 2008):

    1. **Monte Carlo (Dirichlet centrada nos pesos-base)**: sorteia `n_sim` vetores de pesos
       w ~ Dirichlet(concentration · w_base). Com concentration=20, cada peso varia
       aproximadamente ±8–10 p.p. (desvio padrão) em torno do valor original.
    2. **Pesos totalmente aleatórios (Dirichlet(1,1,1,1))**: cenário de incerteza máxima
       — qualquer combinação de pesos é igualmente provável.
    3. **Leave-one-out**: remove um pilar por vez (renormalizando os demais) e o cenário
       de pesos iguais (25% cada).

    Retorna dict com:
      - ``municipios``: DataFrame por município (rank base, mediana, P5–P95, P(Top-k));
      - ``resumo``: métricas globais (Spearman médio/P5, sobreposição média do Top-k);
      - ``cenarios``: DataFrame com os cenários determinísticos (LOO + pesos iguais).
    """
    pillars = df[PILLAR_COLS].apply(pd.to_numeric, errors="coerce").fillna(50.0).to_numpy()
    base_score = pillars @ BASE_WEIGHTS
    base_rank = _rank_desc(base_score[:, None])[:, 0]
    k = min(top_k, len(df))
    rng = np.random.default_rng(seed)

    def _run(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ranks = _rank_desc(pillars @ weights.T)
        return ranks, _spearman_vs_base(ranks, base_rank), _topk_overlap(ranks, base_rank, k)

    # 1. Monte Carlo local (em torno dos pesos-base)
    w_local = rng.dirichlet(concentration * BASE_WEIGHTS, size=n_sim)
    ranks_local, rho_local, ovl_local = _run(w_local)

    # 2. Incerteza máxima (pesos uniformemente aleatórios no simplex)
    w_unif = rng.dirichlet(np.ones(len(PILLAR_COLS)), size=n_sim)
    _, rho_unif, ovl_unif = _run(w_unif)

    # 3. Cenários determinísticos
    scen_names, scen_w = ["Pesos iguais (25% cada)"], [np.full(len(PILLAR_COLS), 0.25)]
    for i, col in enumerate(PILLAR_COLS):
        w = BASE_WEIGHTS.copy()
        w[i] = 0.0
        scen_names.append(f"Sem {PILLAR_LABELS[col]}")
        scen_w.append(w / w.sum())
    _, rho_scen, ovl_scen = _run(np.vstack(scen_w))
    cenarios = pd.DataFrame(
        {
            "cenario": scen_names,
            "pesos": [" / ".join(f"{x * 100:.0f}%" for x in w) for w in scen_w],
            "spearman_vs_base": rho_scen.round(3),
            f"top{k}_mantidos_pct": (ovl_scen * 100).round(1),
        }
    )

    out = pd.DataFrame(
        {
            "municipio": df["municipio"].to_numpy(),
            "ipv_score": base_score.round(1),
            "rank_base": base_rank.astype(int),
            "rank_mediana": np.median(ranks_local, axis=1),
            "rank_p05": np.percentile(ranks_local, 5, axis=1),
            "rank_p95": np.percentile(ranks_local, 95, axis=1),
            f"prob_top{k}": ((ranks_local <= k).mean(axis=1) * 100).round(1),
        },
        index=df.index,
    )
    out["amplitude_p90"] = out["rank_p95"] - out["rank_p05"]

    resumo = {
        "n_municipios": len(df),
        "n_sim": n_sim,
        "top_k": k,
        "concentration": concentration,
        "peso_desvio_pp": (
            np.sqrt(BASE_WEIGHTS * (1 - BASE_WEIGHTS) / (concentration + 1)) * 100
        ).round(1).tolist(),
        "local_spearman_media": float(rho_local.mean()),
        "local_spearman_p05": float(np.percentile(rho_local, 5)),
        "local_topk_media_pct": float(ovl_local.mean() * 100),
        "local_topk_p05_pct": float(np.percentile(ovl_local, 5) * 100),
        "unif_spearman_media": float(rho_unif.mean()),
        "unif_spearman_p05": float(np.percentile(rho_unif, 5)),
        "unif_topk_media_pct": float(ovl_unif.mean() * 100),
        "n_top_k_robustos": int((out[f"prob_top{k}"] >= 90).sum()),
    }
    return {"municipios": out, "resumo": resumo, "cenarios": cenarios}
