"""Motor de similaridade multidimensional entre municípios paulistas via scikit-learn.

Usa k-Nearest Neighbors (kNN) com padronização z-score sobre variáveis
demográficas, econômicas, sociais e fiscais (com log1p nas variáveis de cauda longa):
- População Estimada (IBGE 2026)
- Densidade Demográfica (IBGE 2026)
- Área Territorial (IBGE)
- PIB per capita (IBGE 2023)
- IDHM (PNUD/Censo 2010)
- Taxa de Alfabetização (IBGE Censo 2022)
- Investimento em Saúde per capita (SICONFI)
- Investimento em Educação per capita (SICONFI)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

LOG_FEATURES = [
    "populacao_estimada_2026",
    "densidade_demografica_2026",
    "area_km2",
    "pib_per_capita_2023",
    "investimento_saude_per_capita",
    "investimento_educacao_per_capita",
]

LINEAR_FEATURES = [
    "idhm_2010",
    "taxa_alfabetizacao_2022",
    "pct_pop_0_4",
    "pct_pop_60_mais",
]


def find_similar_cities(
    municipios_df: pd.DataFrame,
    codigo_ibge: int,
    top_k: int = 5,
) -> pd.DataFrame:
    """Retorna os `top_k` municípios mais similares ao município-alvo em SP."""
    df = municipios_df.copy().reset_index(drop=True)

    available_log = [c for c in LOG_FEATURES if c in df.columns]
    available_lin = [c for c in LINEAR_FEATURES if c in df.columns]
    used_cols = available_log + available_lin

    mat_parts = []
    for col in used_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        median_val = float(series.median()) if series.notna().any() else 0.0
        clean = series.fillna(median_val).clip(lower=0).values
        if col in available_log:
            clean = np.log1p(clean)
        mat_parts.append(clean)

    X = np.column_stack(mat_parts)
    X_scaled = StandardScaler().fit_transform(X)

    target_matches = df.index[df["codigo_ibge"] == int(codigo_ibge)].tolist()
    if not target_matches:
        return pd.DataFrame()
    target_idx = target_matches[0]

    nn = NearestNeighbors(n_neighbors=min(top_k + 1, len(df)), metric="euclidean")
    nn.fit(X_scaled)
    distances, indices = nn.kneighbors(X_scaled[target_idx : target_idx + 1])

    peer_rows = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == target_idx:
            continue
        row = df.iloc[idx].to_dict()
        row["distancia_euclidiana"] = round(float(dist), 3)
        row["similaridade_pct"] = round(float(100.0 / (1.0 + dist / np.sqrt(len(used_cols)))), 1)
        peer_rows.append(row)
        if len(peer_rows) >= top_k:
            break

    return pd.DataFrame(peer_rows)
