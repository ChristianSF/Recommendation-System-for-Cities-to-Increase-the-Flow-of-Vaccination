"""Gera as figuras estáticas do README (Fecho Convexo e Diagrama de Voronoi na Capital SP).

Usa exatamente o mesmo motor geoespacial do app (``src/geo_analysis.analyze_city_spatial``),
em SIRGAS 2000 / UTM 23S (EPSG:31983), com as UBS SUS da Capital já refinadas pelo GeoSampa.

Uso:
    python scripts/paper/make_readme_figures.py
Saída:
    docs/img/sp_capital_fecho_convexo_voronoi.png
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import streamlit  # noqa: E402,F401  (cria os loggers antes de silenciá-los)

logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.config import METRIC_CRS  # noqa: E402
from src.data_loader import (  # noqa: E402
    load_capital_districts_geo,
    load_capital_ubs,
    load_municipios,
    load_sp_geometries,
)
from src.geo_analysis import analyze_city_spatial  # noqa: E402

OUT_FILE = ROOT_DIR / "docs" / "img" / "sp_capital_fecho_convexo_voronoi.png"
CAPITAL_IBGE = 3550308


def br(x: float, d: int = 1) -> str:
    """Formata número no padrão pt-BR (1.524,3)."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main() -> None:
    mun = load_municipios()
    row = mun[mun["codigo_ibge"] == CAPITAL_IBGE].iloc[0]
    geo = load_sp_geometries()
    city_geom = geo[geo["codigo_ibge"] == CAPITAL_IBGE]
    ubs = load_capital_ubs()

    spatial = analyze_city_spatial(
        city_gdf_wgs84=city_geom,
        city_ubs_df=ubs,
        population=float(row["populacao_estimada_2026"]),
    )

    city_m = city_geom.to_crs(METRIC_CRS)
    districts_m = load_capital_districts_geo().to_crs(METRIC_CRS)
    ubs_m = spatial.ubs_inside_gdf.to_crs(METRIC_CRS)
    hull_m = gpd.GeoSeries([spatial.convex_hull_wgs84], crs=city_geom.crs).to_crs(METRIC_CRS)
    vor_m = spatial.voronoi_gdf_wgs84.to_crs(METRIC_CRS)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.6), constrained_layout=True)

    # (A) Polígonos + UBS + Fecho Convexo
    ax = axes[0]
    city_m.plot(ax=ax, color="#F1F5F9", edgecolor="#0F172A", linewidth=1.2)
    districts_m.boundary.plot(ax=ax, color="#94A3B8", linewidth=0.4)
    hull_m.plot(ax=ax, facecolor="#0D948822", edgecolor="#0D9488", linewidth=2.0, linestyle="--")
    ubs_m.plot(ax=ax, color="#1D4ED8", markersize=6, alpha=0.85)
    ax.set_title(
        f"(A) Fecho Convexo das {spatial.ubs_inside_count} UBS SUS (recortado ao limite)\n"
        f"cobre {br(spatial.convex_hull_coverage_pct)}% dos {br(spatial.city_area_km2, 0)} km² do município",
        fontsize=11.5,
        loc="left",
    )
    ax.legend(
        handles=[
            Patch(facecolor="#F1F5F9", edgecolor="#0F172A", label="Limite municipal (IBGE)"),
            Line2D([0], [0], color="#94A3B8", lw=0.8, label="96 distritos (GeoSampa)"),
            Patch(facecolor="#0D948822", edgecolor="#0D9488", linestyle="--", label="Fecho Convexo das UBS"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#1D4ED8", markersize=6, label="UBS / Posto SUS"),
        ],
        loc="lower right",
        fontsize=8.5,
        frameon=True,
    )

    # (B) Diagrama de Voronoi recortado ao limite municipal, colorido pela área da célula
    ax = axes[1]
    vmin = max(float(vor_m["area_km2"].min()), 0.1)
    vor_m.plot(
        ax=ax,
        column="area_km2",
        cmap="YlOrRd",
        norm=LogNorm(vmin=vmin, vmax=float(vor_m["area_km2"].max())),
        edgecolor="white",
        linewidth=0.35,
        legend=True,
        legend_kwds={"label": "Área da célula de Voronoi (km², escala log)", "shrink": 0.6},
    )
    city_m.boundary.plot(ax=ax, color="#0F172A", linewidth=1.2)
    ubs_m.plot(ax=ax, color="#0F172A", markersize=2.5)
    ax.set_title(
        "(B) Diagrama de Voronoi: área de influência de cada UBS\n"
        f"célula média {br(spatial.voronoi_mean_area_km2)} km² · máxima {br(spatial.voronoi_max_area_km2, 0)} km²",
        fontsize=11.5,
        loc="left",
    )

    for ax in axes:
        ax.set_axis_off()
        ax.set_aspect("equal")

    fig.suptitle(
        "Município de São Paulo — geoprocessamento métrico (SIRGAS 2000 / UTM 23S)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.01,
        "Fontes: malha municipal IBGE, distritos GeoSampa e UBS SUS do CNES com coordenadas refinadas pelo GeoSampa. "
        "Gerado por scripts/paper/make_readme_figures.py.",
        ha="center",
        fontsize=8,
        color="#475569",
    )

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Figura salva em {OUT_FILE}")


if __name__ == "__main__":
    main()
