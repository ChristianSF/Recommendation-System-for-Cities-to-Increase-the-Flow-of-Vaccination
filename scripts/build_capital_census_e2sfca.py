"""Pipeline de Setores Censitários (IBGE Censo 2022) + Voronoi Populacional + E2SFCA.

Por padrão executa para a Capital de São Paulo (`3550308` — 27.301 setores censitários,
96 distritos e 492 UBS com coordenadas refinadas via GeoSampa), mas pode ser executado
para qualquer município de SP via `--municipio <codigo_ibge_7>`.

Saídas para a Capital (`3550308`):
- `data/processed/sp_capital_voronoi_ubs.geojson` (células de Voronoi ponderadas por população)
- `data/processed/sp_capital_distritos.csv` (enriquecido com E2SFCA, distâncias P50/P90 e vazios >2km/>3km)
- `data/processed/sp_capital_distritos.geojson` (mesmas colunas no GeoJSON dos 96 distritos)
- `data/processed/metadata.json` (bloco `capital_e2sfca`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.census_e2sfca import (
    BENCHMARK_UBS_PER_10K,
    _weighted_quantile,
    compute_municipality_census_e2sfca,
    load_municipality_census_tracts,
)
from src.config import (
    CAPITAL_DISTRICTS_FILE,
    CAPITAL_DISTRICTS_GEOJSON,
    CAPITAL_UBS_FILE,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    GEOJSON_FILE,
    METADATA_FILE,
    MUNICIPIOS_FILE,
    UBS_FILE,
    WGS84_CRS,
)

IBGE_SETORES_GPKG_NAME = "SP_setores_CD2022.gpkg"
IBGE_SETORES_GPKG_URL = (
    "https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/"
    "Agregados_por_Setores_Censitarios/malha_com_atributos/setores/gpkg/UF/SP/SP_setores_CD2022.gpkg"
)
CAPITAL_VORONOI_GEOJSON = DATA_PROCESSED_DIR / "sp_capital_voronoi_ubs.geojson"


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    s = s.upper().replace("'", " ").replace("-", " ").replace("/", " ").replace(".", " ")
    return " ".join(s.split())


def ensure_ibge_gpkg() -> Path:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_RAW_DIR / IBGE_SETORES_GPKG_NAME
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache] Reutilizando {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    print(f"  [download] Baixando {IBGE_SETORES_GPKG_URL} ...")
    tmp = dest.with_suffix(".gpkg.part")
    with requests.get(IBGE_SETORES_GPKG_URL, stream=True, timeout=600, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"  [ok] Salvo {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def run_for_capital(gpkg_path: Path) -> None:
    t0 = time.time()
    print("=== SETORES CENSITÁRIOS (IBGE 2022) + VORONOI POPULACIONAL + E2SFCA — CAPITAL SP ===")

    mun_df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
    sp_row = mun_df[mun_df["codigo_ibge"] == 3550308].iloc[0]
    pop_2026_cap = float(sp_row["populacao_estimada_2026"])
    ans_cov_pct = float(sp_row.get("cobertura_privada_ans_pct", 0.0))
    sus_ratio = max(0.05, 1.0 - ans_cov_pct / 100.0)

    tracts_gdf = load_municipality_census_tracts(gpkg_path, 3550308)
    pop_2022_sum = float(tracts_gdf["pop_2022"].sum())
    scale_factor = pop_2026_cap / pop_2022_sum if pop_2022_sum > 0 else 1.0
    print(
        f"  [ok] {len(tracts_gdf):,} setores censitários carregados | "
        f"Pop 2022={pop_2022_sum:,.0f} -> Fator 2026={scale_factor:.4f} | "
        f"ANS privada={ans_cov_pct:.2f}% (SUS-dep={sus_ratio*100:.2f}%)"
    )

    cap_ubs = pd.read_csv(CAPITAL_UBS_FILE, encoding="utf-8", dtype={"codigo_cnes": str})
    cap_dist_gdf = gpd.read_file(CAPITAL_DISTRICTS_GEOJSON).to_crs(WGS84_CRS)
    city_boundary = cap_dist_gdf.geometry.union_all()

    res = compute_municipality_census_e2sfca(
        tracts_gdf=tracts_gdf,
        ubs_df=cap_ubs,
        city_boundary_wgs84=city_boundary,
        pop_scale_factor=scale_factor,
        sus_dependent_ratio=sus_ratio,
    )

    # Salva GeoJSON das células de Voronoi populacionais das UBS da Capital
    res.voronoi_gdf_wgs84.to_file(CAPITAL_VORONOI_GEOJSON, driver="GeoJSON")
    print(
        f"  [ok] Salvo {CAPITAL_VORONOI_GEOJSON.name} "
        f"({len(res.voronoi_gdf_wgs84)} células Voronoi | {CAPITAL_VORONOI_GEOJSON.stat().st_size / 1e6:.2f} MB)"
    )

    # Agrega métricas censitárias e E2SFCA para os 96 distritos
    tdf = res.tracts_df.copy()
    tdf["chave_dist"] = tdf["nm_dist"].apply(_norm)

    dist_rows = []
    for chave, grp in tdf.groupby("chave_dist"):
        p = grp["pop_2026"].to_numpy(dtype=float)
        p_sum = float(p.sum())
        d = grp["dist_ubs_mais_proxima_km"].to_numpy(dtype=float)
        a_u = grp["e2sfca_ubs_por_10k"].to_numpy(dtype=float)
        a_s = grp["e2sfca_ubs_por_10k_sus"].to_numpy(dtype=float)
        a_d = grp["e2sfca_doses_por_1000"].to_numpy(dtype=float)

        has_p = p > 0
        dist_rows.append(
            {
                "chave_dist": chave,
                "setores_censitarios": int(len(grp)),
                "setores_com_moradores": int(has_p.sum()),
                "e2sfca_score": round(float(np.average(a_u[has_p], weights=p[has_p])), 4) if p_sum > 0 else 0.0,
                "e2sfca_score_sus": round(float(np.average(a_s[has_p], weights=p[has_p])), 4) if p_sum > 0 else 0.0,
                "e2sfca_doses_por_1000": round(float(np.average(a_d[has_p], weights=p[has_p])), 2) if p_sum > 0 else 0.0,
                "dist_media_ubs_km": round(float(np.average(d[has_p], weights=p[has_p])), 3) if p_sum > 0 else np.nan,
                "dist_p90_ubs_km": round(_weighted_quantile(d, p, 0.90), 3) if p_sum > 0 else np.nan,
                "pct_pop_ate_1km": round(float(p[d <= 1.0].sum() / p_sum * 100.0), 1) if p_sum > 0 else 0.0,
                "pct_pop_acima_2km": round(float(p[d > 2.0].sum() / p_sum * 100.0), 1) if p_sum > 0 else 0.0,
                "pct_pop_sem_cobertura_3km": round(float(p[d > 3.0].sum() / p_sum * 100.0), 1) if p_sum > 0 else 0.0,
            }
        )

    df_dist_e2 = pd.DataFrame(dist_rows)
    df_dist_e2["ranking_e2sfca"] = df_dist_e2["e2sfca_score"].rank(ascending=True, method="min").astype(int)

    # Atualiza sp_capital_distritos.csv e sp_capital_distritos.geojson (idempotente)
    e2_cols = [c for c in df_dist_e2.columns if c != "chave_dist"]

    dist_csv = pd.read_csv(CAPITAL_DISTRICTS_FILE, encoding="utf-8")
    dist_csv = dist_csv.drop(columns=[c for c in e2_cols if c in dist_csv.columns])
    dist_csv["chave_dist"] = dist_csv["distrito"].apply(_norm)
    dist_csv = dist_csv.merge(df_dist_e2, on="chave_dist", how="left").drop(columns=["chave_dist"])
    dist_csv.to_csv(CAPITAL_DISTRICTS_FILE, index=False, encoding="utf-8")

    cap_dist_gdf = cap_dist_gdf.drop(columns=[c for c in e2_cols if c in cap_dist_gdf.columns])
    cap_dist_gdf["chave_dist"] = cap_dist_gdf["distrito"].apply(_norm)
    cap_dist_gdf = cap_dist_gdf.merge(df_dist_e2, on="chave_dist", how="left").drop(columns=["chave_dist"])
    cap_dist_gdf.to_file(CAPITAL_DISTRICTS_GEOJSON, driver="GeoJSON")

    # Correlação de Spearman entre indicador ingênuo (hab/UBS dentro do distrito) vs. E2SFCA (sem viés de fronteira)
    valid_cmp = dist_csv.dropna(subset=["hab_por_ubs", "e2sfca_score"])
    rho, pval = spearmanr(valid_cmp["hab_por_ubs"], valid_cmp["e2sfca_score"])

    # Atualiza metadata.json
    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    meta.setdefault("sources", {})["ibge_setores_2022"] = IBGE_SETORES_GPKG_URL
    meta["capital_e2sfca"] = {
        **res.summary,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spearman_hab_ubs_vs_e2sfca": round(float(rho), 4),
        "spearman_pvalue": round(float(pval), 6),
        "benchmark_ubs_por_10k": round(BENCHMARK_UBS_PER_10K, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n--- RESUMO CIENTÍFICO E2SFCA & VORONOI POPULACIONAL (CAPITAL SP, {time.time()-t0:.1f}s) ---")
    print(f"Distância média ponderada do morador até UBS mais próxima: {res.summary['dist_media_pop_km']:.2f} km (P90 = {res.summary['dist_p90_pop_km']:.2f} km)")
    print(f"População a <= 1 km de uma UBS: {res.summary['pct_pop_ate_1km']:.1f}%")
    print(f"População a > 2 km (vazio urbano): {res.summary['pct_pop_acima_2km']:.1f}% | > 3 km (deserto E2SFCA): {res.summary['pct_pop_acima_3km_deserto']:.1f}%")
    print(f"E2SFCA médio: {res.summary['e2sfca_medio_ubs_10k']:.3f} UBS/10k hab. (SUS-dep: {res.summary['e2sfca_medio_sus_ubs_10k']:.3f} | Meta MS = {BENCHMARK_UBS_PER_10K:.3f})")
    print(f"Correlação Spearman (hab/UBS distrital vs. E2SFCA): rho = {rho:.3f} (p = {pval:.4g})")

    print("\nTop 10 PIORES distritos no E2SFCA real (menor acessibilidade espacial):")
    cols_show = ["distrito", "zona", "total_ubs", "hab_por_ubs", "e2sfca_score", "e2sfca_score_sus", "dist_media_ubs_km", "pct_pop_acima_2km"]
    print(dist_csv.sort_values("e2sfca_score", ascending=True).head(10)[cols_show].to_string(index=False))

    print("\nComparação MAUP — Distritos com 0 UBS no limite administrativo vs. seu E2SFCA real:")
    print(dist_csv[dist_csv["total_ubs"] == 0][cols_show].to_string(index=False))

    print("\nTop 10 Células de Voronoi com MAIOR população residente real (UBS mais sobrecarregadas):")
    vor_cols = ["nome_fantasia", "distrito", "zona", "area_voronoi_km2", "populacao_voronoi_2026", "populacao_sus_voronoi", "dist_media_morador_km"]
    print(res.voronoi_gdf_wgs84.sort_values("populacao_voronoi_2026", ascending=False).head(10)[vor_cols].to_string(index=False))


def run_for_any_city(gpkg_path: Path, codigo_ibge_7: int) -> None:
    """Executa Voronoi populacional + E2SFCA para qualquer outro município de SP."""
    mun_df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
    row = mun_df[mun_df["codigo_ibge"] == codigo_ibge_7]
    if row.empty:
        raise ValueError(f"Município {codigo_ibge_7} não encontrado em {MUNICIPIOS_FILE}")
    sp_row = row.iloc[0]
    city_name = str(sp_row["municipio"])
    pop_2026 = float(sp_row["populacao_estimada_2026"])
    sus_ratio = max(0.05, 1.0 - float(sp_row.get("cobertura_privada_ans_pct", 0.0)) / 100.0)

    tracts_gdf = load_municipality_census_tracts(gpkg_path, codigo_ibge_7)
    pop_2022_sum = float(tracts_gdf["pop_2022"].sum())
    scale_factor = pop_2026 / pop_2022_sum if pop_2022_sum > 0 else 1.0

    ubs_all = pd.read_csv(UBS_FILE, encoding="utf-8", dtype={"codigo_cnes": str})
    city_ubs = ubs_all[ubs_all["codigo_ibge_6"] == int(sp_row["codigo_ibge_6"])].copy()

    geo_all = gpd.read_file(GEOJSON_FILE)
    city_boundary = geo_all[geo_all["codigo_ibge"].astype(int) == codigo_ibge_7].geometry.union_all()

    res = compute_municipality_census_e2sfca(
        tracts_gdf=tracts_gdf,
        ubs_df=city_ubs,
        city_boundary_wgs84=city_boundary,
        pop_scale_factor=scale_factor,
        sus_dependent_ratio=sus_ratio,
    )
    out_path = DATA_PROCESSED_DIR / f"voronoi_e2sfca_{codigo_ibge_7}.geojson"
    res.voronoi_gdf_wgs84.to_file(out_path, driver="GeoJSON")
    print(f"[ok] {city_name} ({codigo_ibge_7}): salvo {out_path.name} | resumo={json.dumps(res.summary, ensure_ascii=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Voronoi Populacional + E2SFCA com Setores Censitários IBGE 2022.")
    parser.add_argument(
        "--municipio",
        type=int,
        default=3550308,
        help="Código IBGE de 7 dígitos (padrão: 3550308 = São Paulo Capital).",
    )
    args = parser.parse_args()
    gpkg_path = ensure_ibge_gpkg()

    if args.municipio == 3550308:
        run_for_capital(gpkg_path)
    else:
        run_for_any_city(gpkg_path, args.municipio)


if __name__ == "__main__":
    main()
