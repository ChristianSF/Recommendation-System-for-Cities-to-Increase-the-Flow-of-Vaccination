"""Otimização de localização de salas de vacina — Maximal Covering Location Problem (MCLP).

Pergunta respondida: *se o município puder abrir ``p`` novas salas de vacina (ou estender o
horário de ``p`` UBS), onde elas alcançam o maior número de moradores SUS-dependentes que hoje
estão longe de qualquer posto?*

Modelo (Church & ReVelle, 1974), em SIRGAS 2000 / UTM 23S
------------------------------------------------------------
- Demanda ``i``: setores censitários IBGE 2022 (ponto interno), com peso ``a_i`` = população
  SUS-dependente estimada para 2026 (Censo × fator 2026 × (1 − cobertura ANS)).
- Candidatos ``j``: grade regular de locais possíveis (ex.: 500 m) dentro do município, ou as UBS
  existentes (cenário de turno estendido).
- Cobertura: o setor ``i`` está coberto se existe instalação a até ``R`` metros (``N_i`` = candidatos
  que cobrem ``i``). Setores já cobertos pela rede atual são retirados do problema.

    max  Σ_i a_i · y_i
    s.a. y_i ≤ Σ_{j ∈ N_i} x_j      (só conta como coberto se algum candidato escolhido o alcança)
         Σ_j x_j = p                 (exatamente p novas instalações)
         x_j, y_i ∈ {0, 1}

Resolução:
- **Exata**: programação linear inteira mista via ``scipy.optimize.milp`` (solver HiGHS), sem
  dependências novas;
- **Gulosa**: adiciona, a cada passo, o candidato com maior ganho marginal. Tem garantia de
  ≥ 63% (1 − 1/e) do ótimo e gera a curva "salas abertas × população coberta". Comparar as
  duas mostra o *gap* de otimalidade da heurística.

A distância é euclidiana (linha reta), coerente com o E2SFCA do projeto; tempo de viagem pela
rede viária é uma extensão natural (limitação declarada).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely import contains_xy

from src.config import METRIC_CRS, WGS84_CRS


@dataclass
class MCLPResult:
    """Resultado de um cenário de localização."""

    cenario: str
    p: int
    raio_m: float
    metodo: str
    demanda_total: float
    coberta_antes: float
    ganho: float
    sites: pd.DataFrame  # locais escolhidos, ordenados pelo ganho marginal
    curva: pd.DataFrame  # p × população coberta (método guloso)
    gap_guloso_pct: float | None = None
    tempo_s: float = 0.0
    detalhes: dict = field(default_factory=dict)

    @property
    def coberta_depois(self) -> float:
        return self.coberta_antes + self.ganho

    @property
    def pct_antes(self) -> float:
        return 100.0 * self.coberta_antes / self.demanda_total if self.demanda_total else 0.0

    @property
    def pct_depois(self) -> float:
        return 100.0 * self.coberta_depois / self.demanda_total if self.demanda_total else 0.0


# ---------------------------------------------------------------------------
# Construção do problema
# ---------------------------------------------------------------------------


def candidate_grid(boundary_metric, spacing_m: float = 500.0) -> np.ndarray:
    """Grade regular de locais candidatos (centros de células) dentro do limite municipal."""
    minx, miny, maxx, maxy = boundary_metric.bounds
    xs = np.arange(minx + spacing_m / 2, maxx, spacing_m)
    ys = np.arange(miny + spacing_m / 2, maxy, spacing_m)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    inside = contains_xy(boundary_metric, gx, gy)
    return np.column_stack([gx[inside], gy[inside]])


def coverage_lists(demand_xy: np.ndarray, cand_xy: np.ndarray, radius_m: float) -> list[np.ndarray]:
    """Para cada candidato, os índices dos pontos de demanda a até ``radius_m``."""
    if len(demand_xy) == 0 or len(cand_xy) == 0:
        return [np.empty(0, dtype=int) for _ in range(len(cand_xy))]
    tree = cKDTree(demand_xy)
    return [np.asarray(lst, dtype=int) for lst in tree.query_ball_point(cand_xy, r=radius_m)]


def solve_mclp_greedy(weights: np.ndarray, covers: list[np.ndarray], p: int) -> tuple[list[int], list[float]]:
    """Heurística gulosa: escolhe iterativamente o candidato de maior ganho marginal."""
    covered = np.zeros(len(weights), dtype=bool)
    chosen: list[int] = []
    gains: list[float] = []
    for _ in range(min(p, len(covers))):
        best_j, best_gain = -1, 0.0
        for j, idx in enumerate(covers):
            if idx.size == 0:
                continue
            g = float(weights[idx[~covered[idx]]].sum())
            if g > best_gain:
                best_j, best_gain = j, g
        if best_j < 0:  # nada mais a cobrir
            break
        chosen.append(best_j)
        gains.append(best_gain)
        covered[covers[best_j]] = True
    return chosen, gains


def solve_mclp_exact(
    weights: np.ndarray, covers: list[np.ndarray], p: int, time_limit_s: float = 60.0
) -> list[int]:
    """Solução ótima via MILP (HiGHS). Variáveis: [x_1..x_J, y_1..y_I]."""
    n_c, n_d = len(covers), len(weights)
    p = min(p, n_c)

    # Restrição y_i − Σ_{j∈N_i} x_j ≤ 0  (uma linha por ponto de demanda)
    rows, cols, vals = [], [], []
    for j, idx in enumerate(covers):
        rows.extend(idx.tolist())
        cols.extend([j] * idx.size)
        vals.extend([-1.0] * idx.size)
    rows.extend(range(n_d))
    cols.extend(range(n_c, n_c + n_d))
    vals.extend([1.0] * n_d)
    a_cover = csr_matrix((vals, (rows, cols)), shape=(n_d, n_c + n_d))

    # Restrição Σ x_j = p
    a_p = csr_matrix((np.ones(n_c), (np.zeros(n_c, dtype=int), np.arange(n_c))), shape=(1, n_c + n_d))

    c = np.concatenate([np.zeros(n_c), -np.asarray(weights, dtype=float)])  # milp minimiza
    res = milp(
        c=c,
        constraints=[LinearConstraint(a_cover, -np.inf, 0.0), LinearConstraint(a_p, p, p)],
        integrality=np.concatenate([np.ones(n_c), np.zeros(n_d)]),  # y relaxado: ótimo é inteiro dado x
        bounds=Bounds(0, 1),
        options={"time_limit": time_limit_s, "mip_rel_gap": 1e-4},
    )
    if res.x is None:
        raise RuntimeError(f"MILP sem solução: {res.message}")
    return [int(j) for j in np.flatnonzero(res.x[:n_c] > 0.5)]


def _order_by_marginal_gain(chosen: list[int], weights: np.ndarray, covers: list[np.ndarray]) -> tuple[list[int], list[float]]:
    """Ordena os locais escolhidos pelo ganho marginal (o mais valioso primeiro)."""
    covered = np.zeros(len(weights), dtype=bool)
    remaining, order, gains = list(chosen), [], []
    while remaining:
        best = max(remaining, key=lambda j: weights[covers[j][~covered[covers[j]]]].sum())
        g = float(weights[covers[best][~covered[covers[best]]]].sum())
        order.append(best)
        gains.append(g)
        covered[covers[best]] = True
        remaining.remove(best)
    return order, gains


# ---------------------------------------------------------------------------
# Cenários
# ---------------------------------------------------------------------------


def _demand_arrays(demand_df: pd.DataFrame, weight_col: str) -> tuple[np.ndarray, np.ndarray]:
    xy = demand_df[["x_m", "y_m"]].to_numpy(dtype=float)
    w = pd.to_numeric(demand_df[weight_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return xy, w


def _sites_frame(cand_xy: np.ndarray, order: list[int], gains: list[float], extra: pd.DataFrame | None = None) -> pd.DataFrame:
    pts = gpd.GeoSeries(gpd.points_from_xy(cand_xy[order, 0], cand_xy[order, 1]), crs=METRIC_CRS).to_crs(WGS84_CRS)
    df = pd.DataFrame(
        {
            "ordem": np.arange(1, len(order) + 1),
            "x_m": cand_xy[order, 0],
            "y_m": cand_xy[order, 1],
            "latitude": pts.y.to_numpy(),
            "longitude": pts.x.to_numpy(),
            "ganho_pop": np.round(gains, 0),
        }
    )
    df["ganho_acumulado"] = df["ganho_pop"].cumsum()
    if extra is not None:
        df = pd.concat([df, extra.iloc[order].reset_index(drop=True)], axis=1)
    return df


def _run(
    cenario: str,
    weights_all: np.ndarray,
    uncovered_mask: np.ndarray,
    demand_xy: np.ndarray,
    cand_xy: np.ndarray,
    p: int,
    radius_m: float,
    method: str,
    curve_max: int,
    extra: pd.DataFrame | None = None,
) -> MCLPResult:
    t0 = time.time()
    w_unc = weights_all[uncovered_mask]
    covers = coverage_lists(demand_xy[uncovered_mask], cand_xy, radius_m)

    # Remove candidatos que não cobrem nenhuma demanda descoberta (reduz o MILP)
    useful = np.flatnonzero([c.size > 0 for c in covers])
    covers_u = [covers[j] for j in useful]
    cand_u = cand_xy[useful]
    extra_u = extra.iloc[useful].reset_index(drop=True) if extra is not None else None

    g_order, g_gains = solve_mclp_greedy(w_unc, covers_u, max(p, curve_max))
    curva = pd.DataFrame({"p": np.arange(1, len(g_gains) + 1), "ganho_acumulado": np.cumsum(g_gains)})
    greedy_gain_p = float(np.sum(g_gains[:p]))

    if method == "exato" and covers_u:
        chosen = solve_mclp_exact(w_unc, covers_u, p)
        order, gains = _order_by_marginal_gain(chosen, w_unc, covers_u)
    else:
        order, gains = g_order[:p], g_gains[:p]
    ganho = float(np.sum(gains))
    gap = round(100.0 * (ganho - greedy_gain_p) / ganho, 2) if method == "exato" and ganho > 0 else None

    return MCLPResult(
        cenario=cenario,
        p=p,
        raio_m=radius_m,
        metodo=method,
        demanda_total=float(weights_all.sum()),
        coberta_antes=float(weights_all[~uncovered_mask].sum()),
        ganho=ganho,
        sites=_sites_frame(cand_u, order, gains, extra_u),
        curva=curva,
        gap_guloso_pct=gap,
        tempo_s=round(time.time() - t0, 2),
        detalhes={
            "n_demanda": int(len(weights_all)),
            "n_demanda_descoberta": int(uncovered_mask.sum()),
            "n_candidatos": int(len(cand_xy)),
            "n_candidatos_uteis": int(len(cand_u)),
            "ganho_guloso_mesmo_p": round(greedy_gain_p, 0),
        },
    )


def plan_new_sites(
    demand_df: pd.DataFrame,
    existing_ubs_xy: np.ndarray,
    boundary_metric,
    p: int = 10,
    radius_m: float = 1000.0,
    spacing_m: float = 500.0,
    weight_col: str = "pop_sus_2026",
    method: str = "exato",
    curve_max: int = 30,
) -> MCLPResult:
    """Cenário 1: onde abrir ``p`` novas salas de vacina (candidatos em grade regular)."""
    demand_xy, w = _demand_arrays(demand_df, weight_col)
    dist, _ = cKDTree(existing_ubs_xy).query(demand_xy)
    uncovered = dist > radius_m
    cand_xy = candidate_grid(boundary_metric, spacing_m)
    res = _run("novas_salas", w, uncovered, demand_xy, cand_xy, p, radius_m, method, curve_max)
    res.detalhes["espacamento_grade_m"] = spacing_m
    return res


def plan_extended_hours(
    demand_df: pd.DataFrame,
    ubs_df: pd.DataFrame,
    p: int = 10,
    radius_m: float = 1500.0,
    weight_col: str = "pop_sus_2026",
    method: str = "exato",
    curve_max: int = 30,
) -> MCLPResult:
    """Cenário 2: quais ``p`` UBS (hoje sem turno noturno/24h) devem estender o horário."""
    demand_xy, w = _demand_arrays(demand_df, weight_col)
    ubs_m = gpd.GeoSeries(gpd.points_from_xy(ubs_df["longitude"], ubs_df["latitude"]), crs=WGS84_CRS).to_crs(METRIC_CRS)
    ubs_xy = np.column_stack([ubs_m.x.to_numpy(), ubs_m.y.to_numpy()])
    night = ubs_df["atende_noite"].astype(bool).to_numpy()

    if night.any():
        dist, _ = cKDTree(ubs_xy[night]).query(demand_xy)
        uncovered = dist > radius_m
    else:
        uncovered = np.ones(len(w), dtype=bool)

    extra_cols = [c for c in ("codigo_cnes", "nome_fantasia", "distrito", "subprefeitura", "doses_aplicadas_mes") if c in ubs_df.columns]
    extra = ubs_df.loc[~night, extra_cols].reset_index(drop=True)
    return _run("turno_estendido", w, uncovered, demand_xy, ubs_xy[~night], p, radius_m, method, curve_max, extra)


def attach_district(sites: pd.DataFrame, districts_gdf: gpd.GeoDataFrame, name_col: str = "distrito") -> pd.DataFrame:
    """Anota o distrito de cada local escolhido (join espacial em SIRGAS 2000)."""
    if sites.empty or name_col in sites.columns:
        return sites
    dm = districts_gdf[[name_col, "geometry"]].to_crs(METRIC_CRS)
    pts = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites["x_m"], sites["y_m"]), crs=METRIC_CRS)
    joined = gpd.sjoin(pts, dm, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
