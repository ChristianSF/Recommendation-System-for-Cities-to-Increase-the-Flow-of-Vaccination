"""Análise geoespacial métrica (SIRGAS 2000 / UTM 23S) de cobertura de UBS.

Corrige os problemas da versão legada:
- Projeta geometrias para EPSG:31983 (metros) antes de calcular áreas e distâncias.
- Usa a área real do Convex Hull (km²) e sua razão em relação à área municipal.
- Recorta os polígonos de Voronoi exatamente ao contorno do município.
- Trata com segurança cidades com 0, 1, 2, 3 ou 4+ UBS sem falhas de divisão ou Qhull.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Voronoi
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

from src.config import METRIC_CRS, WGS84_CRS


@dataclass
class SpatialAnalysisResult:
    """Resultado completo da análise geoespacial das UBS de um município."""

    city_polygon_wgs84: object
    city_area_km2: float
    ubs_inside_gdf: gpd.GeoDataFrame
    ubs_total_cnes: int
    ubs_inside_count: int
    ubs_outside_or_unmapped: int
    ubs_night_shift_count: int
    hab_per_ubs: Optional[float]

    # Convex Hull
    convex_hull_wgs84: Optional[object] = None
    convex_hull_area_km2: Optional[float] = None
    convex_hull_coverage_pct: Optional[float] = None

    # Voronoi recortado ao município
    voronoi_gdf_wgs84: Optional[gpd.GeoDataFrame] = None
    voronoi_mean_area_km2: Optional[float] = None
    voronoi_max_area_km2: Optional[float] = None
    voronoi_cv: Optional[float] = None  # Coeficiente de variação das áreas (desigualdade espacial)

    # Distâncias reais (km)
    avg_nearest_ubs_dist_km: Optional[float] = None
    max_territory_dist_to_ubs_km: Optional[float] = None

    notes: list[str] = field(default_factory=list)


def _voronoi_finite_polygons_2d(vor: Voronoi, radius: float | None = None) -> tuple[list[list[int]], np.ndarray]:
    """Reconstrói regiões infinitas de um diagrama de Voronoi 2D em polígonos finitos."""
    if vor.points.shape[1] != 2:
        raise ValueError("Entrada 2D necessária para Voronoi.")

    new_regions: list[list[int]] = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        span = np.ptp(vor.points, axis=0).max()
        radius = max(float(span) * 5.0, 200_000.0)  # mínimo 200 km em UTM

    all_ridges: dict[int, list[tuple[int, int, int]]] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region in enumerate(vor.point_region):
        vertices = vor.regions[region]

        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges.get(p1, [])
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue

            t = vor.points[p2] - vor.points[p1]
            norm = np.linalg.norm(t)
            if norm == 0:
                continue
            t = t / norm
            n = np.array([-t[1], t[0]])

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            if np.all(direction == 0):
                direction = n
            far_point = vor.vertices[v2] + direction * radius

            new_region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        ordered_region = np.array(new_region)[np.argsort(angles)]
        new_regions.append(ordered_region.tolist())

    return new_regions, np.asarray(new_vertices)


def _compute_max_territory_distance_km(city_poly_metric, points_metric: np.ndarray) -> float | None:
    """Calcula a distância máxima (km) entre pontos do contorno/interior do município e a UBS mais próxima."""
    if len(points_metric) == 0:
        return None

    # Amostra pontos ao longo do perímetro do município + vértices para estimar o ponto mais distante
    minx, miny, maxx, maxy = city_poly_metric.bounds
    sample_pts = []

    # Grade de amostragem interna (até ~400 pontos dentro do polígono)
    nx = 20
    ny = 20
    xs = np.linspace(minx, maxx, nx)
    ys = np.linspace(miny, maxy, ny)
    for x in xs:
        for y in ys:
            pt = Point(x, y)
            if city_poly_metric.contains(pt):
                sample_pts.append((x, y))

    # Inclui centróide e pontos extremos do limite
    centroid = city_poly_metric.centroid
    sample_pts.append((centroid.x, centroid.y))

    if not sample_pts:
        return None

    grid = np.asarray(sample_pts)  # (M, 2)
    # Distância euclidiana mínima em metros de cada ponto da grade até alguma UBS
    dists = np.linalg.norm(grid[:, None, :] - points_metric[None, :, :], axis=2)
    min_dists_m = dists.min(axis=1)
    return float(min_dists_m.max() / 1000.0)


def analyze_city_spatial(
    city_gdf_wgs84: gpd.GeoDataFrame,
    city_ubs_df: pd.DataFrame,
    population: float,
) -> SpatialAnalysisResult:
    """Executa análise geoespacial completa para um município específico."""
    notes: list[str] = []

    city_poly_wgs84 = unary_union(city_gdf_wgs84.geometry)
    city_metric_gdf = city_gdf_wgs84.to_crs(METRIC_CRS)
    city_poly_metric = unary_union(city_metric_gdf.geometry)
    city_area_km2 = float(city_poly_metric.area / 1e6)

    ubs_total_cnes = int(len(city_ubs_df))
    ubs_night_shift = int(city_ubs_df.get("atende_noite", pd.Series(dtype=bool)).fillna(False).sum()) if ubs_total_cnes > 0 else 0

    hab_per_ubs = float(population / ubs_total_cnes) if ubs_total_cnes > 0 else None

    # Filtra UBS com coordenadas válidas
    valid_coords = city_ubs_df.dropna(subset=["latitude", "longitude"]).copy()
    if not valid_coords.empty:
        valid_coords = valid_coords[
            valid_coords["latitude"].between(-26.0, -19.0)
            & valid_coords["longitude"].between(-54.0, -43.0)
        ]

    if not valid_coords.empty:
        ubs_gdf_wgs84 = gpd.GeoDataFrame(
            valid_coords,
            geometry=gpd.points_from_xy(valid_coords["longitude"], valid_coords["latitude"]),
            crs=WGS84_CRS,
        )
        # Pequeno buffer (~250m em graus ~0.0025) para tolerar imprecisões de fronteira no CNES
        ubs_inside_wgs84 = ubs_gdf_wgs84[ubs_gdf_wgs84.intersects(city_poly_wgs84.buffer(0.0025))].copy()
    else:
        ubs_inside_wgs84 = gpd.GeoDataFrame(columns=list(city_ubs_df.columns) + ["geometry"], crs=WGS84_CRS)

    ubs_inside_count = int(len(ubs_inside_wgs84))
    ubs_outside = max(ubs_total_cnes - ubs_inside_count, 0)

    if ubs_outside > 0:
        notes.append(
            f"{ubs_outside} UBS registradas no CNES para este município não possuem coordenadas válidas dentro do limite territorial."
        )

    result = SpatialAnalysisResult(
        city_polygon_wgs84=city_poly_wgs84,
        city_area_km2=city_area_km2,
        ubs_inside_gdf=ubs_inside_wgs84,
        ubs_total_cnes=ubs_total_cnes,
        ubs_inside_count=ubs_inside_count,
        ubs_outside_or_unmapped=ubs_outside,
        ubs_night_shift_count=ubs_night_shift,
        hab_per_ubs=hab_per_ubs,
        notes=notes,
    )

    if ubs_inside_count == 0:
        notes.append("Nenhuma UBS georreferenciada dentro do município para cálculo espacial.")
        return result

    ubs_metric = ubs_inside_wgs84.to_crs(METRIC_CRS)
    coords_metric = np.column_stack([ubs_metric.geometry.x.values, ubs_metric.geometry.y.values])

    # Remove coordenadas exatamente duplicadas (comum quando duas unidades ficam no mesmo endereço)
    unique_coords_metric, unique_idx = np.unique(np.round(coords_metric, 1), axis=0, return_index=True)
    n_unique = len(unique_coords_metric)

    # Distância máxima do território à UBS mais próxima
    result.max_territory_dist_to_ubs_km = _compute_max_territory_distance_km(city_poly_metric, unique_coords_metric)

    # Distância média até a UBS vizinha mais próxima
    if n_unique >= 2:
        diff = unique_coords_metric[:, None, :] - unique_coords_metric[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist_matrix, np.inf)
        result.avg_nearest_ubs_dist_km = float(dist_matrix.min(axis=1).mean() / 1000.0)

    # Convex Hull (requer >= 3 pontos não-colineares)
    if n_unique >= 3:
        try:
            hull = ConvexHull(unique_coords_metric)
            hull_poly_metric = Polygon(unique_coords_metric[hull.vertices])
            # Recorta ao município para evitar contabilizar área fora da cidade
            hull_clipped_metric = hull_poly_metric.intersection(city_poly_metric)
            hull_area_km2 = float(hull_clipped_metric.area / 1e6)
            hull_gdf_wgs84 = gpd.GeoSeries([hull_clipped_metric], crs=METRIC_CRS).to_crs(WGS84_CRS)

            result.convex_hull_wgs84 = hull_gdf_wgs84.iloc[0]
            result.convex_hull_area_km2 = hull_area_km2
            result.convex_hull_coverage_pct = float(min((hull_area_km2 / city_area_km2) * 100.0, 100.0)) if city_area_km2 > 0 else 0.0
        except Exception:
            notes.append("As UBS georreferenciadas são colineares; não foi possível formar um Fecho Convexo com área > 0.")
    else:
        notes.append("São necessárias ao menos 3 UBS em pontos distintos para calcular o Fecho Convexo.")

    # Diagrama de Voronoi recortado ao polígono do município
    if n_unique >= 4:
        try:
            vor = Voronoi(unique_coords_metric)
            regions, vertices = _voronoi_finite_polygons_2d(vor)
            clipped_cells = []
            cell_areas_km2 = []
            ubs_names = []

            unique_rows = ubs_inside_wgs84.iloc[unique_idx].reset_index(drop=True)

            for idx, region in enumerate(regions):
                poly = Polygon(vertices[region])
                if not poly.is_valid:
                    poly = poly.buffer(0)
                clipped = poly.intersection(city_poly_metric)
                if clipped.is_empty:
                    continue
                area_km2 = float(clipped.area / 1e6)
                clipped_cells.append(clipped)
                cell_areas_km2.append(area_km2)
                ubs_names.append(str(unique_rows.loc[idx, "nome_fantasia"]))

            if clipped_cells:
                vor_gdf_metric = gpd.GeoDataFrame(
                    {"ubs_nome": ubs_names, "area_km2": cell_areas_km2},
                    geometry=clipped_cells,
                    crs=METRIC_CRS,
                )
                result.voronoi_gdf_wgs84 = vor_gdf_metric.to_crs(WGS84_CRS)
                areas_arr = np.asarray(cell_areas_km2)
                result.voronoi_mean_area_km2 = float(areas_arr.mean())
                result.voronoi_max_area_km2 = float(areas_arr.max())
                result.voronoi_cv = float(areas_arr.std() / areas_arr.mean()) if areas_arr.mean() > 0 else 0.0
        except Exception:
            notes.append("Não foi possível gerar o Diagrama de Voronoi (pontos colineares ou degenerados).")
    elif n_unique in (2, 3):
        notes.append("O Diagrama de Voronoi 2D requer ao menos 4 UBS em localizações distintas.")

    return result
