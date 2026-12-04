"""Estatística Espacial Formal: Autocorrelação Espacial Global (Moran's I) e Local (LISA).

Implementa a metodologia clássica de Anselin (1995) em projeção métrica SIRGAS 2000
(EPSG:31983), usando matriz de vizinhança Queen padronizada por linha e testes de
permutação condicional (Monte Carlo, semente fixa para 100% de reprodutibilidade):

- Moran's I Global: mede o grau de agrupamento espacial em todo o território (-1 a +1),
  com z-score e pseudo p-valor via permutação.
- LISA (Local Indicators of Spatial Association): classifica cada polígono em:
  * Alto-Alto (Hotspot crítico): valor alto cercado por vizinhos altos (p < alpha)
  * Baixo-Baixo (Coldspot): valor baixo cercado por vizinhos baixos (p < alpha)
  * Alto-Baixo (Outlier Alto): valor alto cercado por vizinhos baixos (p < alpha)
  * Baixo-Alto (Outlier Baixo): valor baixo cercado por vizinhos altos (p < alpha)
  * Não significativo (p >= alpha)
- Ajuste de Benjamini-Hochberg (FDR) incluído para controle de múltiplos testes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import METRIC_CRS

LISA_CATEGORIES = [
    "Alto-Alto (Hotspot)",
    "Baixo-Baixo (Coldspot)",
    "Alto-Baixo (Outlier Alto)",
    "Baixo-Alto (Outlier Baixo)",
    "Não significativo",
]

LISA_COLOR_MAP = {
    "Alto-Alto (Hotspot)": "#DC2626",
    "Baixo-Baixo (Coldspot)": "#2563EB",
    "Alto-Baixo (Outlier Alto)": "#F97316",
    "Baixo-Alto (Outlier Baixo)": "#38BDF8",
    "Não significativo": "#E2E8F0",
    "Sem dado": "#CBD5E1",
}


@dataclass
class MoranLisaResult:
    """Resultado consolidado de Moran's I Global e LISA Local."""

    metric_col: str
    n_obs: int
    moran_i: float
    expected_i: float
    z_score: float
    p_value_perm: float
    permutations: int
    alpha: float
    mean_neighbors: float
    islands_linked: list[str] = field(default_factory=list)
    cluster_counts: dict[str, int] = field(default_factory=dict)
    cluster_counts_fdr: dict[str, int] = field(default_factory=dict)
    results_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    def interpretation_pt(self) -> str:
        """Retorna interpretação estatística concisa em português."""
        sig = "estatisticamente significativo" if self.p_value_perm < self.alpha else "não significativo"
        if self.p_value_perm >= self.alpha:
            pattern = "padrão espacial compatível com aleatoriedade"
        elif self.moran_i > 0.35:
            pattern = "forte agrupamento espacial (clusters regionais bem definidos)"
        elif self.moran_i > 0.15:
            pattern = "agrupamento espacial moderado"
        elif self.moran_i > 0:
            pattern = "agrupamento espacial fraco, porém significativo"
        else:
            pattern = "dispersão espacial negativa (contraste entre vizinhos)"
        return (
            f"Moran's I = {self.moran_i:.4f} (z = {self.z_score:.2f}, p = {self.p_value_perm:.4f}, "
            f"{self.permutations} permutações): {sig} — {pattern}."
        )


def build_queen_weights(
    gdf: gpd.GeoDataFrame,
    id_col: str | None = None,
    link_islands_knn: bool = True,
) -> tuple[sparse.csr_matrix, list[list[int]], dict[str, Any]]:
    """Constrói matriz esparsa de vizinhança Queen padronizada por linha em SIRGAS 2000.

    Polígonos isolados (ilhas, ex.: Ilhabela em SP) são opcionalmente conectados ao
    vizinho geométrico mais próximo em metros (k=1) para preservar cobertura completa.
    """
    gdf_metric = gdf.to_crs(METRIC_CRS).reset_index(drop=True)
    geoms = gdf_metric.geometry.values
    n = len(geoms)
    sindex = gdf_metric.sindex

    neighbors: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        gi = geoms[i]
        if gi is None or gi.is_empty:
            continue
        candidates = sindex.intersection(gi.bounds)
        nb = [int(j) for j in candidates if j != i and gi.intersects(geoms[j])]
        neighbors[i] = nb

    islands_linked: list[str] = []
    if link_islands_knn and n > 1:
        for i in range(n):
            if len(neighbors[i]) == 0 and geoms[i] is not None and not geoms[i].is_empty:
                dists = [
                    (float(geoms[i].distance(geoms[j])), j)
                    for j in range(n)
                    if j != i and geoms[j] is not None and not geoms[j].is_empty
                ]
                if dists:
                    _, nearest_j = min(dists, key=lambda t: t[0])
                    neighbors[i].append(nearest_j)
                    if i not in neighbors[nearest_j]:
                        neighbors[nearest_j].append(i)
                    label = str(gdf_metric.loc[i, id_col]) if id_col and id_col in gdf_metric.columns else str(i)
                    islands_linked.append(label)

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    weights_val: list[float] = []
    for i, nb in enumerate(neighbors):
        k = len(nb)
        if k == 0:
            continue
        w = 1.0 / k
        rows_idx.extend([i] * k)
        cols_idx.extend(nb)
        weights_val.extend([w] * k)

    W = sparse.csr_matrix((weights_val, (rows_idx, cols_idx)), shape=(n, n), dtype=float)
    meta = {
        "n": n,
        "mean_neighbors": float(np.mean([len(nb) for nb in neighbors])) if n > 0 else 0.0,
        "islands_linked": islands_linked,
    }
    return W, neighbors, meta


def _bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Ajuste de Benjamini-Hochberg (False Discovery Rate) para múltiplos testes."""
    n = len(p_values)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adj = ranked * n / np.arange(1, n + 1, dtype=float)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def compute_moran_lisa(
    gdf: gpd.GeoDataFrame,
    value_col: str,
    id_col: str | None = None,
    permutations: int = 999,
    alpha: float = 0.05,
    seed: int = 42,
    link_islands_knn: bool = True,
) -> MoranLisaResult:
    """Calcula Moran's I Global e LISA Local (Anselin 1995) para uma variável do GeoDataFrame."""
    work = gdf.reset_index(drop=True).copy()
    vals_raw = pd.to_numeric(work[value_col], errors="coerce")
    valid_mask = vals_raw.notna().values

    valid_gdf = work.loc[valid_mask].reset_index(drop=True)
    x = vals_raw.loc[valid_mask].to_numpy(dtype=float)
    n = len(x)

    if n < 5 or np.std(x) == 0:
        empty_df = pd.DataFrame(
            {
                "z_val": np.nan,
                "z_lag": np.nan,
                "local_i": np.nan,
                "p_sim": np.nan,
                "p_fdr": np.nan,
                "lisa_cluster": "Sem dado",
                "lisa_cluster_fdr": "Sem dado",
                "n_neighbors": 0,
            },
            index=work.index,
        )
        return MoranLisaResult(
            metric_col=value_col,
            n_obs=n,
            moran_i=0.0,
            expected_i=0.0,
            z_score=0.0,
            p_value_perm=1.0,
            permutations=permutations,
            alpha=alpha,
            mean_neighbors=0.0,
            results_df=empty_df,
        )

    W, neighbors, meta = build_queen_weights(valid_gdf, id_col=id_col, link_islands_knn=link_islands_knn)

    # Padronização z-score (variância populacional ddof=0 para identidade mean(I_i) == I)
    x_mean = float(np.mean(x))
    x_std = float(np.std(x, ddof=0))
    z = (x - x_mean) / x_std

    # Spatial lag (Wz)
    wz = np.asarray(W.dot(z)).ravel()
    s0 = float(W.sum())

    # Global Moran's I
    moran_i = float((n / s0) * (np.dot(z, wz) / np.dot(z, z))) if s0 > 0 else 0.0
    expected_i = -1.0 / (n - 1)

    # Permutação global Monte Carlo (reprodutível)
    rng = np.random.default_rng(seed)
    denom = float(np.dot(z, z))
    perm_is = np.empty(permutations, dtype=float)
    for m in range(permutations):
        zp = rng.permutation(z)
        perm_is[m] = (n / s0) * (np.dot(zp, W.dot(zp)) / denom)

    perm_mean = float(np.mean(perm_is))
    perm_std = float(np.std(perm_is, ddof=1))
    z_score = float((moran_i - perm_mean) / perm_std) if perm_std > 0 else 0.0

    # Pseudo p-valor bilateral via permutação global
    n_ge = int(np.sum(perm_is >= moran_i))
    n_le = int(np.sum(perm_is <= moran_i))
    p_one_sided = (min(n_ge, n_le) + 1.0) / (permutations + 1.0)
    p_value_perm = float(min(2.0 * p_one_sided, 1.0))

    # Local Moran's I (LISA — Anselin 1995)
    local_i = z * wz

    # Permutação condicional vetorizada por grau k (mantém z_i fixo, sorteia k vizinhos sem reposição de z_{-i})
    degrees = np.array([len(nb) for nb in neighbors], dtype=int)
    p_sim = np.ones(n, dtype=float)

    for k in np.unique(degrees):
        if k <= 0:
            continue
        idxs = np.where(degrees == k)[0]
        if k >= n - 1:
            # Todos os demais polígonos são vizinhos: lag condicional é constante
            for i in idxs:
                p_sim[i] = 1.0
            continue
        # Amostra k vizinhos distintos sem reposição de [0, n-2] por permutação
        rand_vals = rng.random((permutations, n - 1))
        chosen = np.argpartition(rand_vals, k, axis=1)[:, :k]  # (M, k) em [0, n-2]

        for i in idxs:
            # Mapeia [0, n-2] -> [0, n-1] \ {i}
            mapped = chosen + (chosen >= i)
            sim_lag = z[mapped].mean(axis=1)  # (M,)
            sim_i = z[i] * sim_lag
            obs = local_i[i]
            ge = int(np.sum(sim_i >= obs))
            le = int(np.sum(sim_i <= obs))
            p_sim[i] = min(2.0 * ((min(ge, le) + 1.0) / (permutations + 1.0)), 1.0)

    p_fdr = _bh_fdr(p_sim)

    def _classify(p_arr: np.ndarray) -> list[str]:
        labels: list[str] = []
        for zi, wzi, pi, deg in zip(z, wz, p_arr, degrees):
            if deg == 0 or pi >= alpha:
                labels.append("Não significativo")
            elif zi > 0 and wzi > 0:
                labels.append("Alto-Alto (Hotspot)")
            elif zi < 0 and wzi < 0:
                labels.append("Baixo-Baixo (Coldspot)")
            elif zi > 0 and wzi < 0:
                labels.append("Alto-Baixo (Outlier Alto)")
            else:
                labels.append("Baixo-Alto (Outlier Baixo)")
        return labels

    clusters_raw = _classify(p_sim)
    clusters_fdr = _classify(p_fdr)

    res_valid = pd.DataFrame(
        {
            "z_val": np.round(z, 4),
            "z_lag": np.round(wz, 4),
            "local_i": np.round(local_i, 4),
            "p_sim": np.round(p_sim, 4),
            "p_fdr": np.round(p_fdr, 4),
            "lisa_cluster": clusters_raw,
            "lisa_cluster_fdr": clusters_fdr,
            "n_neighbors": degrees,
        },
        index=work.index[valid_mask],
    )

    res_full = pd.DataFrame(
        {
            "z_val": np.nan,
            "z_lag": np.nan,
            "local_i": np.nan,
            "p_sim": np.nan,
            "p_fdr": np.nan,
            "lisa_cluster": "Sem dado",
            "lisa_cluster_fdr": "Sem dado",
            "n_neighbors": 0,
        },
        index=work.index,
    )
    res_full.loc[res_valid.index] = res_valid

    counts_raw = {cat: int((res_valid["lisa_cluster"] == cat).sum()) for cat in LISA_CATEGORIES}
    counts_fdr = {cat: int((res_valid["lisa_cluster_fdr"] == cat).sum()) for cat in LISA_CATEGORIES}

    return MoranLisaResult(
        metric_col=value_col,
        n_obs=n,
        moran_i=round(moran_i, 4),
        expected_i=round(expected_i, 4),
        z_score=round(z_score, 3),
        p_value_perm=round(p_value_perm, 4),
        permutations=permutations,
        alpha=alpha,
        mean_neighbors=round(meta["mean_neighbors"], 2),
        islands_linked=meta["islands_linked"],
        cluster_counts=counts_raw,
        cluster_counts_fdr=counts_fdr,
        results_df=res_full,
    )
