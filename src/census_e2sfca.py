"""Motor Científico de Acessibilidade Espacial: Voronoi Populacional + E2SFCA (Setores Censitários IBGE 2022).

Implementa dois métodos padrão-ouro em Epidemiologia Espacial e Geografia da Saúde,
projetados em SIRGAS 2000 / UTM 23S (EPSG:31983) e aplicáveis a qualquer município de SP:

1. Voronoi Ponderado por População (Setores Censitários IBGE 2022):
   - Recorta as células de Voronoi das UBS ao limite municipal.
   - Aloca os setores censitários (v0001 — população residente) em cada célula, eliminando
     a distorção de áreas desabitadas (parques, represas, áreas rurais vazias).
   - Calcula população real, área urbana, distância média ponderada do morador e taxa
     de sobrecarga efetiva por célula de atendimento.

2. E2SFCA — Enhanced Two-Step Floating Catchment Area (Luo & Qi, 2009):
   - Elimina o viés de fronteira administrativa (MAUP) permitindo que moradores cruzem
     limites de distritos/bairros até qualquer UBS dentro do raio de alcance d0.
   - Decaimento discreto em 3 bandas urbanas (Luo & Qi 2009, decaimento lento):
       * Banda 1: 0,0 – 1,0 km (caminhável)        -> peso W = 1,00
       * Banda 2: 1,0 – 2,0 km (curto deslocamento)-> peso W = 0,68
       * Banda 3: 2,0 – 3,0 km (alcance estendido) -> peso W = 0,22
       * > 3,0 km                                  -> peso W = 0,00
   - Passo 1 (Razão Oferta/Demanda por UBS j):
       R_j = S_j / sum_{k: d_kj <= d0} (P_k * W(d_kj))
   - Passo 2 (Índice de Acessibilidade Espacial SPAI por setor censitário k):
       A_k = sum_{j: d_kj <= d0} (R_j * W(d_kj)) * 10.000
     Unidade: UBS efetivas acessíveis por 10.000 habitantes (referência MS 1:12.000 = 0,833).
   - Calcula também variante ajustada por população exclusivamente SUS-dependente (ANS)
     e variante ponderada pela produção real de doses PNI de cada UBS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.spatial import Voronoi, cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

from src.config import METRIC_CRS, WGS84_CRS
from src.geo_analysis import _voronoi_finite_polygons_2d

# Bandas padrão E2SFCA urbano (Luo & Qi, 2009 — Health & Place)
DEFAULT_E2SFCA_BANDS: tuple[tuple[float, float], ...] = (
    (1000.0, 1.00),  # 0 a 1 km
    (2000.0, 0.68),  # 1 a 2 km
    (3000.0, 0.22),  # 2 a 3 km
)
BENCHMARK_UBS_PER_10K = 10_000.0 / 12_000.0  # 0.8333 UBS / 10k hab. (meta MS)


@dataclass
class CensusE2SFCAResult:
    """Resultado completo do cálculo E2SFCA + Voronoi populacional para um município."""

    codigo_ibge: str
    tracts_df: pd.DataFrame  # Métricas por setor censitário (sem geometria p/ leveza)
    voronoi_gdf_wgs84: gpd.GeoDataFrame  # Células de Voronoi ponderadas por população
    ubs_e2sfca_df: pd.DataFrame  # Métricas Passo 1 por UBS individual
    summary: dict[str, Any]


def _distance_weight(dist_m: np.ndarray, bands: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Retorna peso de decaimento E2SFCA para um vetor de distâncias em metros."""
    w = np.zeros_like(dist_m, dtype=float)
    prev = -1.0
    for upper_m, weight in bands:
        mask = (dist_m > prev) & (dist_m <= upper_m)
        w[mask] = weight
        prev = upper_m
    return w


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Quantil ponderado pela população (ex.: P90 da distância até a UBS mais próxima)."""
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    v = values[valid]
    w = weights[valid]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def load_municipality_census_tracts(gpkg_path: Path, codigo_ibge_7: str | int) -> gpd.GeoDataFrame:
    """Carrega apenas os setores censitários do IBGE Censo 2022 para um município (via SQL WHERE)."""
    cd_mun = str(int(codigo_ibge_7)).zfill(7)
    gdf = pyogrio.read_dataframe(
        gpkg_path,
        where=f"CD_MUN = '{cd_mun}'",
        columns=["CD_SETOR", "SITUACAO", "AREA_KM2", "CD_MUN", "NM_MUN", "CD_DIST", "NM_DIST", "v0001", "v0002", "v0007"],
    )
    if gdf.empty:
        raise ValueError(f"Nenhum setor censitário encontrado para CD_MUN='{cd_mun}' em {gpkg_path}")
    gdf["pop_2022"] = pd.to_numeric(gdf["v0001"], errors="coerce").fillna(0.0)
    gdf["domicilios_2022"] = pd.to_numeric(gdf["v0002"], errors="coerce").fillna(0.0)
    gdf["area_setor_km2"] = pd.to_numeric(gdf["AREA_KM2"], errors="coerce").fillna(0.0)
    return gdf


def compute_municipality_census_e2sfca(
    tracts_gdf: gpd.GeoDataFrame,
    ubs_df: pd.DataFrame,
    city_boundary_wgs84: Any | None = None,
    pop_scale_factor: float = 1.0,
    sus_dependent_ratio: float = 1.0,
    bands: tuple[tuple[float, float], ...] = DEFAULT_E2SFCA_BANDS,
) -> CensusE2SFCAResult:
    """Executa E2SFCA (Luo & Qi 2009) e Voronoi Ponderado por População sobre setores censitários."""
    if tracts_gdf.empty:
        raise ValueError("GeoDataFrame de setores censitários está vazio.")

    cd_mun = str(tracts_gdf["CD_MUN"].iloc[0])
    d0_m = max(b[0] for b in bands)

    # 1. Projeta setores para SIRGAS 2000 métrico e extrai pontos representativos (representative_point garante ponto interno)
    tracts_m = tracts_gdf.to_crs(METRIC_CRS).reset_index(drop=True)
    rep_pts = tracts_m.geometry.representative_point()
    tract_xy = np.column_stack([rep_pts.x.values, rep_pts.y.values])

    pop_2022 = tracts_m["pop_2022"].to_numpy(dtype=float)
    pop_2026 = pop_2022 * float(pop_scale_factor)
    pop_sus = pop_2026 * float(sus_dependent_ratio)

    # 2. Prepara UBS válidas em SIRGAS 2000
    ubs_valid = ubs_df.dropna(subset=["latitude", "longitude"]).copy().reset_index(drop=True)
    ubs_gdf_wgs84 = gpd.GeoDataFrame(
        ubs_valid,
        geometry=gpd.points_from_xy(ubs_valid["longitude"], ubs_valid["latitude"]),
        crs=WGS84_CRS,
    )
    ubs_m = ubs_gdf_wgs84.to_crs(METRIC_CRS).reset_index(drop=True)
    ubs_xy = np.column_stack([ubs_m.geometry.x.values, ubs_m.geometry.y.values])
    n_ubs = len(ubs_m)
    n_tracts = len(tracts_m)

    doses_ubs = (
        pd.to_numeric(ubs_m["doses_aplicadas_mes"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "doses_aplicadas_mes" in ubs_m.columns
        else np.zeros(n_ubs, dtype=float)
    )

    # 3. Distância mínima de cada setor até a UBS mais próxima (via cKDTree)
    if n_ubs > 0:
        ubs_tree = cKDTree(ubs_xy)
        nearest_dist_m, nearest_ubs_idx = ubs_tree.query(tract_xy, k=1)
        nearest_dist_km = nearest_dist_m / 1000.0
    else:
        nearest_dist_km = np.full(n_tracts, np.nan, dtype=float)

    # 4. E2SFCA — Passo 1 (para cada UBS j, soma demanda ponderada dos setores k a <= d0)
    tract_tree = cKDTree(tract_xy)
    # Lista de índices de setores dentro de d0 para cada UBS
    catchment_lists = tract_tree.query_ball_point(ubs_xy, r=d0_m) if n_ubs > 0 else []

    r_j_unit = np.zeros(n_ubs, dtype=float)
    r_j_sus = np.zeros(n_ubs, dtype=float)
    r_j_doses = np.zeros(n_ubs, dtype=float)
    weighted_pop_ubs = np.zeros(n_ubs, dtype=float)
    tracts_in_catchment = np.zeros(n_ubs, dtype=int)

    # Acumuladores do Passo 2 por setor censitário k
    a_k_unit = np.zeros(n_tracts, dtype=float)
    a_k_sus = np.zeros(n_tracts, dtype=float)
    a_k_doses = np.zeros(n_tracts, dtype=float)
    ubs_within_d0_count = np.zeros(n_tracts, dtype=int)

    for j in range(n_ubs):
        k_idx = np.asarray(catchment_lists[j], dtype=int)
        if k_idx.size == 0:
            continue
        diffs = tract_xy[k_idx] - ubs_xy[j]
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        w = _distance_weight(dists, bands)
        nonzero = w > 0
        if not nonzero.any():
            continue
        k_idx = k_idx[nonzero]
        w = w[nonzero]

        dem_total = float(np.dot(pop_2026[k_idx], w))
        dem_sus = float(np.dot(pop_sus[k_idx], w))
        weighted_pop_ubs[j] = dem_total
        tracts_in_catchment[j] = int(k_idx.size)

        if dem_total > 0:
            r_j_unit[j] = 1.0 / dem_total
            r_j_doses[j] = doses_ubs[j] / dem_total
            a_k_unit[k_idx] += r_j_unit[j] * w * 10_000.0
            a_k_doses[k_idx] += r_j_doses[j] * w * 1_000.0
        if dem_sus > 0:
            r_j_sus[j] = 1.0 / dem_sus
            a_k_sus[k_idx] += r_j_sus[j] * w * 10_000.0

        ubs_within_d0_count[k_idx] += 1

    # 5. Voronoi Ponderado por População (agrupando coordenadas idênticas para não perder unidades co-localizadas)
    rounded_xy = np.round(ubs_xy, 1)
    coord_groups: dict[tuple[float, float], list[int]] = {}
    for j, (x_val, y_val) in enumerate(rounded_xy):
        coord_groups.setdefault((float(x_val), float(y_val)), []).append(j)

    unique_keys = list(coord_groups.keys())
    unique_xy = np.asarray(unique_keys, dtype=float)

    if city_boundary_wgs84 is not None:
        city_poly_m = gpd.GeoSeries([city_boundary_wgs84], crs=WGS84_CRS).to_crs(METRIC_CRS).iloc[0]
    else:
        city_poly_m = unary_union(tracts_m.geometry)

    # Polígonos de Voronoi recortados ao limite municipal (requer >= 4 pontos distintos não-colineares)
    is_urban = tracts_m["SITUACAO"].astype(str).str.lower().str.contains("urb").to_numpy()
    tract_area_km2 = tracts_m["area_setor_km2"].to_numpy(dtype=float)

    vor_rows = []
    vor_geoms = []
    if len(unique_xy) >= 4:
        try:
            vor = Voronoi(unique_xy)
            regions, vertices = _voronoi_finite_polygons_2d(vor)

            # Associa cada setor censitário à célula de Voronoi mais próxima (equivalente à pertinência em Voronoi euclidiano)
            unique_tree = cKDTree(unique_xy)
            vor_dist_m, vor_cell_idx = unique_tree.query(tract_xy, k=1)

            for u_idx, region in enumerate(regions):
                poly = Polygon(vertices[region])
                if not poly.is_valid:
                    poly = poly.buffer(0)
                clipped = poly.intersection(city_poly_m)
                if clipped.is_empty:
                    continue

                member_ubs_idxs = coord_groups[unique_keys[u_idx]]
                primary_j = member_ubs_idxs[0]
                primary = ubs_m.iloc[primary_j]

                mask_t = vor_cell_idx == u_idx
                p22_cell = float(pop_2022[mask_t].sum())
                p26_cell = float(pop_2026[mask_t].sum())
                psus_cell = float(pop_sus[mask_t].sum())
                n_setores_cell = int(mask_t.sum())
                area_urb_cell = float(tract_area_km2[mask_t & is_urban].sum())
                dist_med_cell = (
                    float(np.average(vor_dist_m[mask_t] / 1000.0, weights=pop_2026[mask_t]))
                    if p26_cell > 0
                    else float(np.mean(vor_dist_m[mask_t] / 1000.0)) if n_setores_cell > 0 else np.nan
                )

                n_units = len(member_ubs_idxs)
                doses_cell = float(doses_ubs[member_ubs_idxs].sum())
                has_night = bool(ubs_m.iloc[member_ubs_idxs].get("atende_noite", pd.Series(False)).fillna(False).any())
                area_geo_km2 = float(clipped.area / 1e6)

                vor_geoms.append(clipped)
                vor_rows.append(
                    {
                        "codigo_cnes": str(primary.get("codigo_cnes", "")),
                        "nome_fantasia": str(primary.get("nome_fantasia", f"UBS {u_idx}")),
                        "distrito": str(primary.get("distrito", "")),
                        "zona": str(primary.get("zona", "")),
                        "n_ubs_no_local": n_units,
                        "atende_noite": has_night,
                        "doses_aplicadas_mes": int(round(doses_cell)),
                        "area_voronoi_km2": round(area_geo_km2, 3),
                        "area_urbana_km2": round(area_urb_cell, 3),
                        "setores_censitarios": n_setores_cell,
                        "populacao_voronoi_2022": int(round(p22_cell)),
                        "populacao_voronoi_2026": int(round(p26_cell)),
                        "populacao_sus_voronoi": int(round(psus_cell)),
                        "hab_por_ubs_voronoi": round(p26_cell / n_units, 1),
                        "hab_sus_por_ubs_voronoi": round(psus_cell / n_units, 1),
                        "doses_por_1000_hab_voronoi": round((doses_cell / p26_cell) * 1000.0, 2) if p26_cell > 0 else 0.0,
                        "dist_media_morador_km": round(dist_med_cell, 3) if np.isfinite(dist_med_cell) else np.nan,
                        "e2sfca_demanda_ponderada": int(round(float(np.mean(weighted_pop_ubs[member_ubs_idxs])))),
                        "e2sfca_r_j_por_10k": round(float(np.sum(r_j_unit[member_ubs_idxs])) * 10_000.0, 4),
                    }
                )
        except Exception:
            vor_rows = []
            vor_geoms = []
    elif 1 <= len(unique_xy) <= 3:
        # Fallback sem tesselação Voronoi: aloca cada setor à UBS mais próxima e usa o limite municipal quando há 1 UBS
        unique_tree = cKDTree(unique_xy)
        vor_dist_m, vor_cell_idx = unique_tree.query(tract_xy, k=1)
        if len(unique_xy) == 1:
            member_ubs_idxs = coord_groups[unique_keys[0]]
            primary = ubs_m.iloc[member_ubs_idxs[0]]
            p22_cell = float(pop_2022.sum())
            p26_cell = float(pop_2026.sum())
            psus_cell = float(pop_sus.sum())
            n_units = len(member_ubs_idxs)
            doses_cell = float(doses_ubs[member_ubs_idxs].sum())
            dist_med_cell = (
                float(np.average(vor_dist_m / 1000.0, weights=pop_2026))
                if p26_cell > 0
                else float(np.mean(vor_dist_m / 1000.0)) if n_tracts > 0 else np.nan
            )
            vor_geoms.append(city_poly_m)
            vor_rows.append(
                {
                    "codigo_cnes": str(primary.get("codigo_cnes", "")),
                    "nome_fantasia": str(primary.get("nome_fantasia", "UBS 0")),
                    "distrito": str(primary.get("distrito", "")),
                    "zona": str(primary.get("zona", "")),
                    "n_ubs_no_local": n_units,
                    "atende_noite": bool(ubs_m.iloc[member_ubs_idxs].get("atende_noite", pd.Series(False)).fillna(False).any()),
                    "doses_aplicadas_mes": int(round(doses_cell)),
                    "area_voronoi_km2": round(float(city_poly_m.area / 1e6), 3),
                    "area_urbana_km2": round(float(tract_area_km2[is_urban].sum()), 3),
                    "setores_censitarios": int(n_tracts),
                    "populacao_voronoi_2022": int(round(p22_cell)),
                    "populacao_voronoi_2026": int(round(p26_cell)),
                    "populacao_sus_voronoi": int(round(psus_cell)),
                    "hab_por_ubs_voronoi": round(p26_cell / n_units, 1),
                    "hab_sus_por_ubs_voronoi": round(psus_cell / n_units, 1),
                    "doses_por_1000_hab_voronoi": round((doses_cell / p26_cell) * 1000.0, 2) if p26_cell > 0 else 0.0,
                    "dist_media_morador_km": round(dist_med_cell, 3) if np.isfinite(dist_med_cell) else np.nan,
                    "e2sfca_demanda_ponderada": int(round(float(np.mean(weighted_pop_ubs[member_ubs_idxs])))),
                    "e2sfca_r_j_por_10k": round(float(np.sum(r_j_unit[member_ubs_idxs])) * 10_000.0, 4),
                }
            )

    if vor_geoms:
        voronoi_gdf_wgs84 = gpd.GeoDataFrame(vor_rows, geometry=vor_geoms, crs=METRIC_CRS).to_crs(WGS84_CRS)
    else:
        voronoi_gdf_wgs84 = gpd.GeoDataFrame(
            columns=[
                "codigo_cnes", "nome_fantasia", "distrito", "zona", "n_ubs_no_local",
                "atende_noite", "doses_aplicadas_mes", "area_voronoi_km2", "area_urbana_km2",
                "setores_censitarios", "populacao_voronoi_2022", "populacao_voronoi_2026",
                "populacao_sus_voronoi", "hab_por_ubs_voronoi", "hab_sus_por_ubs_voronoi",
                "doses_por_1000_hab_voronoi", "dist_media_morador_km", "e2sfca_demanda_ponderada",
                "e2sfca_r_j_por_10k", "geometry",
            ],
            geometry="geometry",
            crs=WGS84_CRS,
        )

    # 6. Tabela de saída por setor censitário (sem geometria p/ ser compacta e rápida)
    tracts_out = pd.DataFrame(
        {
            "cd_setor": tracts_m["CD_SETOR"].astype(str),
            "situacao": tracts_m["SITUACAO"].astype(str),
            "cd_dist": tracts_m["CD_DIST"].astype(str),
            "nm_dist": tracts_m["NM_DIST"].astype(str),
            "area_setor_km2": np.round(tract_area_km2, 5),
            "pop_2022": np.round(pop_2022, 0).astype(int),
            "pop_2026": np.round(pop_2026, 1),
            "pop_sus": np.round(pop_sus, 1),
            "dist_ubs_mais_proxima_km": np.round(nearest_dist_km, 4),
            "ubs_no_raio_3km": ubs_within_d0_count,
            "e2sfca_ubs_por_10k": np.round(a_k_unit, 4),
            "e2sfca_ubs_por_10k_sus": np.round(a_k_sus, 4),
            "e2sfca_doses_por_1000": np.round(a_k_doses, 2),
        }
    )

    ubs_e2sfca_df = pd.DataFrame(
        {
            "codigo_cnes": ubs_m["codigo_cnes"].astype(str) if "codigo_cnes" in ubs_m.columns else [str(i) for i in range(n_ubs)],
            "e2sfca_demanda_ponderada": np.round(weighted_pop_ubs, 0).astype(int),
            "e2sfca_setores_no_raio": tracts_in_catchment,
            "e2sfca_r_j_por_10k": np.round(r_j_unit * 10_000.0, 4),
            "e2sfca_r_j_sus_por_10k": np.round(r_j_sus * 10_000.0, 4),
        }
    )

    # 7. Resumo estatístico municipal
    total_pop_26 = float(pop_2026.sum())
    has_pop = pop_2026 > 0
    mean_dist_km = float(np.average(nearest_dist_km[has_pop], weights=pop_2026[has_pop])) if total_pop_26 > 0 else np.nan
    p90_dist_km = _weighted_quantile(nearest_dist_km, pop_2026, 0.90)
    mean_e2sfca = float(np.average(a_k_unit[has_pop], weights=pop_2026[has_pop])) if total_pop_26 > 0 else np.nan
    mean_e2sfca_sus = float(np.average(a_k_sus[has_pop], weights=pop_2026[has_pop])) if total_pop_26 > 0 else np.nan

    pct_1km = float(pop_2026[nearest_dist_km <= 1.0].sum() / total_pop_26 * 100.0) if total_pop_26 > 0 else 0.0
    pct_gt2km = float(pop_2026[nearest_dist_km > 2.0].sum() / total_pop_26 * 100.0) if total_pop_26 > 0 else 0.0
    pct_gt3km = float(pop_2026[nearest_dist_km > (d0_m / 1000.0)].sum() / total_pop_26 * 100.0) if total_pop_26 > 0 else 0.0
    pct_abaixo_meta_ms = float(pop_2026[a_k_unit < BENCHMARK_UBS_PER_10K].sum() / total_pop_26 * 100.0) if total_pop_26 > 0 else 0.0

    summary = {
        "codigo_ibge": cd_mun,
        "setores_total": int(n_tracts),
        "setores_com_moradores": int(has_pop.sum()),
        "ubs_georreferenciadas": int(n_ubs),
        "celulas_voronoi_unicas": int(len(voronoi_gdf_wgs84)),
        "d0_km": round(d0_m / 1000.0, 2),
        "bands": [{"max_km": round(b[0] / 1000.0, 2), "weight": b[1]} for b in bands],
        "sus_dependent_ratio": round(float(sus_dependent_ratio), 4),
        "dist_media_pop_km": round(mean_dist_km, 3),
        "dist_p90_pop_km": round(p90_dist_km, 3),
        "pct_pop_ate_1km": round(pct_1km, 2),
        "pct_pop_acima_2km": round(pct_gt2km, 2),
        "pct_pop_acima_3km_deserto": round(pct_gt3km, 2),
        "e2sfca_medio_ubs_10k": round(mean_e2sfca, 4),
        "e2sfca_medio_sus_ubs_10k": round(mean_e2sfca_sus, 4),
        "pct_pop_abaixo_meta_ms_bruto": round(pct_abaixo_meta_ms, 2),
    }

    return CensusE2SFCAResult(
        codigo_ibge=cd_mun,
        tracts_df=tracts_out,
        voronoi_gdf_wgs84=voronoi_gdf_wgs84,
        ubs_e2sfca_df=ubs_e2sfca_df,
        summary=summary,
    )
