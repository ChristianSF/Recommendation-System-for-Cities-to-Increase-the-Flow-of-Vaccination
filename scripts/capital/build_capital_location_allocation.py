"""Otimização de localização (MCLP) de salas de vacina na Capital SP.

Etapas:
1. Constrói a base leve de demanda por setor censitário IBGE 2022 (27.301 setores) com
   população 2026 e população SUS-dependente (ANS), em coordenadas SIRGAS 2000 / UTM 23S
   → ``data/processed/sp_capital_demanda_setores.parquet`` (usada pelo app, sem o GPKG bruto).
2. Roda os cenários padrão e salva os resultados em ``data/processed/localizacao/``:
   - novas salas de vacina (p = 5, 10, 20; raio 1 km = trecho caminhável do E2SFCA);
   - turno estendido em UBS existentes (p = 10; raio 1,5 km).

Uso:
    python scripts/capital/build_capital_location_allocation.py
    python scripts/capital/build_capital_location_allocation.py --raio 1500 --p 5 10 20 --metodo exato

Requer ``data/raw/SP_setores_CD2022.gpkg`` (baixado por ``scripts/capital/build_capital_census_e2sfca.py``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import streamlit  # noqa: E402,F401  (cria os loggers antes de silenciá-los)

logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.census_e2sfca import load_municipality_census_tracts  # noqa: E402
from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, METRIC_CRS, WGS84_CRS  # noqa: E402
from src.data_loader import load_capital_ubs, load_municipios, load_sp_geometries  # noqa: E402
from src.location_allocation import attach_district, plan_extended_hours, plan_new_sites  # noqa: E402

CAPITAL_IBGE = 3550308
DEMAND_FILE = DATA_PROCESSED_DIR / "sp_capital_demanda_setores.parquet"
OUT_DIR = DATA_PROCESSED_DIR / "localizacao"


def build_demand() -> pd.DataFrame:
    mun = load_municipios()
    row = mun[mun["codigo_ibge"] == CAPITAL_IBGE].iloc[0]
    sus_ratio = max(0.05, 1.0 - float(row.get("cobertura_privada_ans_pct", 0.0)) / 100.0)

    tracts = load_municipality_census_tracts(DATA_RAW_DIR / "SP_setores_CD2022.gpkg", CAPITAL_IBGE)
    scale = float(row["populacao_estimada_2026"]) / float(tracts["pop_2022"].sum())
    tracts_m = tracts.to_crs(METRIC_CRS)
    pts = tracts_m.geometry.representative_point()

    demand = pd.DataFrame(
        {
            "cd_setor": tracts_m["CD_SETOR"].astype(str),
            "distrito": tracts_m["NM_DIST"].astype(str),
            "x_m": pts.x.round(1),
            "y_m": pts.y.round(1),
            "pop_2022": tracts_m["pop_2022"].astype(float),
            "pop_2026": (tracts_m["pop_2022"] * scale).round(1),
            "pop_sus_2026": (tracts_m["pop_2022"] * scale * sus_ratio).round(1),
        }
    )
    demand = demand[demand["pop_2022"] > 0].reset_index(drop=True)
    demand.attrs = {"fator_2026": scale, "razao_sus": sus_ratio}
    DEMAND_FILE.parent.mkdir(parents=True, exist_ok=True)
    demand.to_parquet(DEMAND_FILE, index=False)
    print(
        f"[ok] Demanda: {len(demand):,} setores habitados | pop. 2026 = {demand['pop_2026'].sum():,.0f} | "
        f"SUS-dependente = {demand['pop_sus_2026'].sum():,.0f} ({sus_ratio:.1%}) → {DEMAND_FILE.name}"
    )
    return demand


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--raio", type=float, default=1000.0, help="Raio de cobertura das novas salas (m).")
    ap.add_argument("--raio-noturno", type=float, default=1500.0)
    ap.add_argument("--grade", type=float, default=500.0, help="Espaçamento da grade de candidatos (m).")
    ap.add_argument("--metodo", choices=["exato", "guloso"], default="exato")
    args = ap.parse_args()

    demand = build_demand()
    ubs = load_capital_ubs()
    ubs_m = gpd.GeoSeries(gpd.points_from_xy(ubs["longitude"], ubs["latitude"]), crs=WGS84_CRS).to_crs(METRIC_CRS)
    ubs_xy = np.column_stack([ubs_m.x, ubs_m.y])
    geo = load_sp_geometries()
    boundary_m = geo[geo["codigo_ibge"] == CAPITAL_IBGE].to_crs(METRIC_CRS).geometry.union_all()
    districts_m = gpd.read_file(DATA_PROCESSED_DIR / "sp_capital_distritos.geojson").to_crs(METRIC_CRS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    resumo = []
    for p in args.p:
        r = plan_new_sites(demand, ubs_xy, boundary_m, p=p, radius_m=args.raio, spacing_m=args.grade, method=args.metodo)
        sites = attach_district(r.sites, districts_m)
        sites.to_csv(OUT_DIR / f"novas_salas_p{p}_r{int(args.raio)}.csv", index=False, encoding="utf-8")
        if p == max(args.p):
            r.curva.to_csv(OUT_DIR / f"curva_novas_salas_r{int(args.raio)}.csv", index=False)
        resumo.append(_summary(r))
        print(_line(r))

    r = plan_extended_hours(demand, ubs, p=10, radius_m=args.raio_noturno, method=args.metodo)
    r.sites.to_csv(OUT_DIR / f"turno_estendido_p10_r{int(args.raio_noturno)}.csv", index=False, encoding="utf-8")
    resumo.append(_summary(r))
    print(_line(r))

    (OUT_DIR / "resumo_cenarios.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados em {OUT_DIR}")


def _summary(r) -> dict:
    return {
        "cenario": r.cenario,
        "p": r.p,
        "raio_m": r.raio_m,
        "metodo": r.metodo,
        "pop_sus_total": round(r.demanda_total),
        "coberta_antes": round(r.coberta_antes),
        "pct_antes": round(r.pct_antes, 2),
        "ganho": round(r.ganho),
        "pct_depois": round(r.pct_depois, 2),
        "ganho_medio_por_local": round(r.ganho / max(len(r.sites), 1)),
        "gap_guloso_pct": r.gap_guloso_pct,
        "tempo_s": r.tempo_s,
        **r.detalhes,
    }


def _line(r) -> str:
    gap = f" | guloso {r.gap_guloso_pct:.2f}% abaixo do ótimo" if r.gap_guloso_pct is not None else ""
    return (
        f"[{r.cenario} p={r.p} R={r.raio_m:.0f} m] cobertura SUS {r.pct_antes:.1f}% → {r.pct_depois:.1f}% "
        f"(+{r.ganho:,.0f} moradores){gap} | {r.tempo_s:.1f}s"
    )


if __name__ == "__main__":
    main()
