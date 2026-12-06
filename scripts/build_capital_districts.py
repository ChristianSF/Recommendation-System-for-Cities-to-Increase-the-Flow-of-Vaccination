"""ETL intra-municipal dos 96 Distritos Administrativos da Capital de São Paulo.

Fontes oficiais utilizadas:
1. IBGE Censo Demográfico 2022 (Tabela 9923 — Nível N10 Distritos de São Paulo 3550308)
2. GeoSampa / Prefeitura de São Paulo (malha oficial dos 96 distritos e 32 subprefeituras)
3. CNES / Ministério da Saúde (UBS e Postos SUS ativos na Capital — sp_ubs_cnes.csv)
4. PNI / Ministério da Saúde (doses aplicadas por CNES/vacina na Capital — sp_pni_ubs_vacinas.csv)

Gera:
- data/processed/sp_capital_distritos.csv
- data/processed/sp_capital_distritos.geojson
- data/processed/sp_capital_ubs_distrito.csv
"""

from __future__ import annotations

import io
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    METRIC_CRS,
    MUNICIPIOS_FILE,
    PNI_UBS_VACCINES_FILE,
    UBS_FILE,
    WGS84_CRS,
)

CAPITAL_DISTRICTS_CSV = DATA_PROCESSED_DIR / "sp_capital_distritos.csv"
CAPITAL_DISTRICTS_GEOJSON = DATA_PROCESSED_DIR / "sp_capital_distritos.geojson"
CAPITAL_UBS_CSV = DATA_PROCESSED_DIR / "sp_capital_ubs_distrito.csv"

IBGE_9923_SP_URL = (
    "https://servicodados.ibge.gov.br/api/v3/agregados/9923/periodos/2022/variaveis/93"
    "?localidades=N10[N6[3550308]]"
)
GEOSAMPA_DISTRICTS_URL = (
    "https://raw.githubusercontent.com/codigourbano/distritos-sp/master/distritos-sp.geojson"
)

# Mapeamento oficial das 32 Subprefeituras para as 5 Grandes Zonas da Capital
SUBPREF_TO_ZONA = {
    "SE": "Centro",
    "MOOCA": "Zona Leste",
    "ARICANDUVA-FORMOSA-CARRAO": "Zona Leste",
    "CIDADE TIRADENTES": "Zona Leste",
    "ERMELINO MATARAZZO": "Zona Leste",
    "GUAIANASES": "Zona Leste",
    "ITAIM PAULISTA": "Zona Leste",
    "ITAQUERA": "Zona Leste",
    "PENHA": "Zona Leste",
    "SAO MATEUS": "Zona Leste",
    "SAO MIGUEL": "Zona Leste",
    "SAPOPEMBA": "Zona Leste",
    "VILA PRUDENTE": "Zona Leste",
    "CASA VERDE-CACHOEIRINHA": "Zona Norte",
    "FREGUESIA-BRASILANDIA": "Zona Norte",
    "JACANA-TREMEMBE": "Zona Norte",
    "PERUS": "Zona Norte",
    "PIRITUBA-JARAGUA": "Zona Norte",
    "SANTANA-TUCURUVI": "Zona Norte",
    "VILA MARIA-VILA GUILHERME": "Zona Norte",
    "BUTANTA": "Zona Oeste",
    "LAPA": "Zona Oeste",
    "PINHEIROS": "Zona Oeste",
    "CAMPO LIMPO": "Zona Sul",
    "CAPELA DO SOCORRO": "Zona Sul",
    "CIDADE ADEMAR": "Zona Sul",
    "IPIRANGA": "Zona Sul",
    "JABAQUARA": "Zona Sul",
    "M BOI MIRIM": "Zona Sul",
    "PARELHEIROS": "Zona Sul",
    "SANTO AMARO": "Zona Sul",
    "VILA MARIANA": "Zona Sul",
}


GEOSAMPA_UBS_WFS_URL = (
    "https://wfs.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs"
    "?service=WFS&version=2.0.0&request=GetFeature"
    "&typeNames=geoportal:equipamento_saude_ubs_posto_centro"
    "&outputFormat=application/json&srsName=EPSG:4326"
)


def _norm(text: str) -> str:
    """Remove acentos, pontuação simples e padroniza maiúsculas para join 100% confiável."""
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    s = s.upper().replace("'", " ").replace("-", " ").replace("/", " ").replace(".", " ")
    return " ".join(s.split())


SUBPREF_TO_ZONA_NORM = {_norm(k): v for k, v in SUBPREF_TO_ZONA.items()}


def fetch_ibge_districts_pop() -> pd.DataFrame:
    """Busca população oficial (Censo 2022) dos 96 distritos de São Paulo na API do IBGE."""
    print("[1/4] Coletando população dos 96 distritos de São Paulo (IBGE Censo 2022 — Tabela 9923)...")
    r = requests.get(IBGE_9923_SP_URL, timeout=60)
    r.raise_for_status()
    series = r.json()[0]["resultados"][0]["series"]

    rows = []
    for item in series:
        loc_id = int(item["localidade"]["id"])
        raw_name = item["localidade"]["nome"]
        clean_name = raw_name.split(" - ")[0].strip()
        pop = int(float(item["serie"]["2022"]))
        rows.append(
            {
                "codigo_distrito_ibge": loc_id,
                "distrito": clean_name,
                "chave_nome": _norm(clean_name),
                "populacao_censo_2022": pop,
            }
        )
    df = pd.DataFrame(rows)
    print(f"  [ok] {len(df)} distritos IBGE carregados | População Censo 2022 total: {df['populacao_censo_2022'].sum():,}")
    return df


def fetch_geosampa_districts() -> gpd.GeoDataFrame:
    """Baixa os 96 polígonos oficiais dos distritos de São Paulo (GeoSampa)."""
    print("[2/4] Baixando polígonos dos 96 distritos da Capital (GeoSampa GeoJSON)...")
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_RAW_DIR / "distritos_sp_capital_raw.geojson"
    if not cache_path.exists():
        r = requests.get(GEOSAMPA_DISTRICTS_URL, timeout=60)
        r.raise_for_status()
        cache_path.write_bytes(r.content)
        print(f"  [download] Salvo {cache_path.name} ({cache_path.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"  [cache] Reutilizando {cache_path.name}")

    gdf = gpd.read_file(cache_path)
    gdf = gdf.to_crs(WGS84_CRS) if gdf.crs else gdf.set_crs(WGS84_CRS)
    gdf["chave_nome"] = gdf["ds_nome"].apply(_norm)
    gdf["subprefeitura"] = gdf["ds_subpref"].astype(str).str.strip().str.title()
    gdf["zona"] = gdf["ds_subpref"].apply(lambda s: SUBPREF_TO_ZONA_NORM.get(_norm(s), "Outra"))

    gdf["area_km2"] = (gdf.to_crs(METRIC_CRS).geometry.area / 1e6).round(2)
    print(f"  [ok] {len(gdf)} polígonos carregados | Zonas: {gdf['zona'].value_counts().to_dict()}")
    return gdf


def refine_ubs_coords_with_geosampa(ubs_sp: pd.DataFrame) -> pd.DataFrame:
    """Corrige coordenadas imprecisas do CNES (ex: fallback na Praça da Sé) usando WFS oficial do GeoSampa."""
    print("[3/4] Refinando coordenadas das UBS da Capital via WFS oficial do GeoSampa...")
    cache_path = DATA_RAW_DIR / "geosampa_ubs_sp.geojson"
    try:
        if not cache_path.exists():
            r = requests.get(GEOSAMPA_UBS_WFS_URL, timeout=45)
            r.raise_for_status()
            cache_path.write_bytes(r.content)
        gs_gdf = gpd.read_file(cache_path).to_crs(WGS84_CRS)
    except Exception as exc:
        print(f"  [aviso] Não foi possível consultar GeoSampa WFS ({exc}); usando coordenadas originais do CNES.")
        return ubs_sp

    # Indexa GeoSampa por CEP limpo (8 dígitos) e por nome normalizado
    gs_by_cep: dict[str, tuple[float, float]] = {}
    gs_by_name: dict[str, tuple[float, float]] = {}
    for _, r in gs_gdf.iterrows():
        if r.geometry is None or r.geometry.is_empty:
            continue
        lat, lon = float(r.geometry.y), float(r.geometry.x)
        cep_clean = "".join(ch for ch in str(r.get("cd_cep_equipamento", "")) if ch.isdigit()).zfill(8)
        if len(cep_clean) == 8 and cep_clean != "00000000":
            gs_by_cep[cep_clean] = (lat, lon)
        nm_clean = _norm(r.get("nm_equipamento", ""))
        if nm_clean:
            gs_by_name[nm_clean] = (lat, lon)

    ubs_out = ubs_sp.copy()
    corrected = 0
    for idx, row in ubs_out.iterrows():
        cep8 = "".join(ch for ch in str(row.get("cep", "")) if ch.isdigit()).zfill(8)
        nm = _norm(row.get("nome_fantasia", ""))
        new_coord = gs_by_cep.get(cep8) or gs_by_name.get(nm)
        if new_coord is not None:
            old_lat, old_lon = float(row["latitude"]), float(row["longitude"])
            new_lat, new_lon = new_coord
            # Atualiza quando a diferença for > 100m (corrige pontos deslocados para a Praça da Sé ou fora da divisa)
            dist_km = np.hypot((old_lat - new_lat) * 111.0, (old_lon - new_lon) * 102.0)
            if dist_km > 0.1:
                ubs_out.at[idx, "latitude"] = new_lat
                ubs_out.at[idx, "longitude"] = new_lon
                corrected += 1

    print(f"  [ok] GeoSampa WFS ({len(gs_gdf)} UBS oficiais): {corrected} coordenadas CNES refinadas/corrigidas.")
    return ubs_out


def build_capital_analysis() -> pd.DataFrame:
    """Cruza os 96 distritos (IBGE + GeoSampa) com as 493 UBS CNES e doses PNI da Capital."""
    ibge_dist = fetch_ibge_districts_pop()
    geo_dist = fetch_geosampa_districts()

    # Merge 1:1 por nome normalizado (corrigindo eventuais pequenas variações de grafia)
    geo_keys = set(geo_dist["chave_nome"])
    ibge_keys = set(ibge_dist["chave_nome"])
    missing = ibge_keys - geo_keys
    if missing:
        print(f"  [aviso] Chaves sem match direto: {missing} vs {geo_keys - ibge_keys}")
        # Mapeamento manual de eventuais diferenças ortográficas (ex: Moóca vs Mooca, São Luís vs São Luis)
        alias_map = {
            "JARDIM SAO LUIS": "JARDIM SAO LUIZ",
            "JARDIM SAO LUIZ": "JARDIM SAO LUIS",
        }
        geo_dist["chave_nome"] = geo_dist["chave_nome"].replace(alias_map)

    gdf = geo_dist.merge(ibge_dist, on="chave_nome", how="inner")
    if len(gdf) != 96:
        raise RuntimeError(f"Esperados 96 distritos após merge, obtidos {len(gdf)}.")

    # Escala estimativa populacional 2026 proporcionalmente ao total IBGE 2026 da Capital
    mun_df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
    sp_row = mun_df[mun_df["codigo_ibge"] == 3550308].iloc[0]
    pop_2026_capital = float(sp_row["populacao_estimada_2026"])
    pop_2022_sum = float(gdf["populacao_censo_2022"].sum())
    growth_factor = pop_2026_capital / pop_2022_sum
    gdf["populacao_estimada_2026"] = (gdf["populacao_censo_2022"] * growth_factor).round(0).astype(int)
    gdf["densidade_demografica"] = (gdf["populacao_estimada_2026"] / gdf["area_km2"]).round(1)

    print("[4/4] Cruzando 493 UBS SUS (CNES + GeoSampa) e doses PNI por posto com os 96 distritos...")
    ubs_all = pd.read_csv(UBS_FILE, encoding="utf-8", dtype={"codigo_cnes": str, "cep": str})
    ubs_sp = ubs_all[ubs_all["codigo_ibge_6"] == 355030].dropna(subset=["latitude", "longitude"]).copy()
    ubs_sp["codigo_cnes"] = ubs_sp["codigo_cnes"].str.strip().str.zfill(7)
    ubs_sp = refine_ubs_coords_with_geosampa(ubs_sp)

    ubs_gdf = gpd.GeoDataFrame(
        ubs_sp,
        geometry=gpd.points_from_xy(ubs_sp["longitude"], ubs_sp["latitude"]),
        crs=WGS84_CRS,
    )

    # Spatial join: ponto dentro do polígono do distrito
    joined = gpd.sjoin(
        ubs_gdf,
        gdf[["codigo_distrito_ibge", "distrito", "subprefeitura", "zona", "geometry"]],
        how="left",
        predicate="within",
    )

    # Para eventuais poucas UBS exatamente na divisa ou com pequena imprecisão de GPS (dentro de 1 km), associa ao distrito mais próximo
    unmatched_mask = joined["codigo_distrito_ibge"].isna()
    if unmatched_mask.any():
        dist_metric = gdf[["codigo_distrito_ibge", "distrito", "subprefeitura", "zona", "geometry"]].to_crs(METRIC_CRS)
        unm_metric = ubs_gdf.loc[unmatched_mask].to_crs(METRIC_CRS)
        nearest = gpd.sjoin_nearest(unm_metric, dist_metric, how="left", max_distance=1500, distance_col="dist_m")
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        for col in ["codigo_distrito_ibge", "distrito", "subprefeitura", "zona"]:
            joined.loc[unmatched_mask, col] = nearest[col].values

    # Remove eventuais pontos realmente fora da Capital (>1.5km)
    n_outside = int(joined["codigo_distrito_ibge"].isna().sum())
    if n_outside > 0:
        print(f"  [info] {n_outside} UBS com coordenada CNES >1,5km fora da Capital foram excluídas da alocação distrital.")
    joined_valid = joined.dropna(subset=["codigo_distrito_ibge"]).copy()
    joined_valid["codigo_distrito_ibge"] = joined_valid["codigo_distrito_ibge"].astype(int)

    # Agrega métricas das UBS por distrito
    agg_ubs = joined_valid.groupby("codigo_distrito_ibge", as_index=False).agg(
        total_ubs=("codigo_cnes", "count"),
        ubs_turno_noturno=("atende_noite", "sum"),
        ubs_vacinando=("doses_aplicadas_mes", lambda s: int((s > 0).sum())),
        doses_aplicadas_mes=("doses_aplicadas_mes", "sum"),
    )
    agg_ubs["ubs_turno_noturno"] = agg_ubs["ubs_turno_noturno"].astype(int)

    # Agrega top 5 vacinas por distrito a partir de sp_pni_ubs_vacinas.csv
    top_vac_dist: dict[int, str] = {}
    if PNI_UBS_VACCINES_FILE.exists():
        ubs_vac = pd.read_csv(PNI_UBS_VACCINES_FILE, encoding="utf-8", dtype={"codigo_cnes": str})
        ubs_vac_sp = ubs_vac[ubs_vac["codigo_ibge_6"] == 355030].copy()
        ubs_vac_sp["codigo_cnes"] = ubs_vac_sp["codigo_cnes"].str.strip().str.zfill(7)
        cnes_to_dist = joined_valid.set_index("codigo_cnes")["codigo_distrito_ibge"].to_dict()
        ubs_vac_sp["codigo_distrito_ibge"] = ubs_vac_sp["codigo_cnes"].map(cnes_to_dist)
        valid_vac = ubs_vac_sp.dropna(subset=["codigo_distrito_ibge"])
        dist_vac_counters: dict[int, Counter[str]] = defaultdict(Counter)
        for d_id, vac_name, cnt in zip(
            valid_vac["codigo_distrito_ibge"].astype(int),
            valid_vac["vacina"],
            valid_vac["doses"],
        ):
            dist_vac_counters[d_id][str(vac_name)] += int(cnt)
        for d_id, counter in dist_vac_counters.items():
            top_vac_dist[d_id] = ", ".join(f"{v} ({c:,})".replace(",", ".") for v, c in counter.most_common(5))

    gdf = gdf.merge(agg_ubs, on="codigo_distrito_ibge", how="left")
    for col in ["total_ubs", "ubs_turno_noturno", "ubs_vacinando", "doses_aplicadas_mes"]:
        gdf[col] = gdf[col].fillna(0).astype(int)

    pop26 = gdf["populacao_estimada_2026"].astype(float)
    gdf["hab_por_ubs"] = np.where(gdf["total_ubs"] > 0, (pop26 / gdf["total_ubs"]).round(0), np.nan)
    gdf["pct_ubs_noturnas"] = np.where(
        gdf["total_ubs"] > 0, (gdf["ubs_turno_noturno"] / gdf["total_ubs"] * 100.0).round(1), 0.0
    )
    gdf["doses_por_1000_hab"] = np.where(pop26 > 0, (gdf["doses_aplicadas_mes"] / pop26 * 1000.0).round(2), 0.0)
    gdf["doses_por_ubs"] = np.where(
        gdf["ubs_vacinando"] > 0, (gdf["doses_aplicadas_mes"] / gdf["ubs_vacinando"]).round(1), 0.0
    )
    gdf["top_vacinas_distrito"] = gdf["codigo_distrito_ibge"].map(lambda d: top_vac_dist.get(d, "Sem registros"))

    # Score de Prioridade de Investimento Distrital (0 a 100)
    # Combina: pressão hab./UBS (40%), baixo ritmo doses/1k hab. (30%), alta carga doses/UBS (15%) e falta de turno noturno (15%)
    r_hab = gdf["hab_por_ubs"].rank(pct=True) * 100.0
    r_hab = np.where(gdf["total_ubs"] == 0, 100.0, r_hab)
    r_low_pace = (1.0 - gdf["doses_por_1000_hab"].rank(pct=True)) * 100.0
    r_overload = gdf["doses_por_ubs"].rank(pct=True) * 100.0
    r_no_night = (1.0 - gdf["pct_ubs_noturnas"].rank(pct=True)) * 100.0

    gdf["score_prioridade"] = (
        0.40 * r_hab + 0.30 * r_low_pace + 0.15 * r_overload + 0.15 * r_no_night
    ).round(1)
    gdf["faixa_prioridade"] = pd.cut(
        gdf["score_prioridade"],
        bins=[-1, 40, 58, 74, 101],
        labels=["Controlada", "Moderada", "Alta", "Crítica"],
    ).astype(str)
    gdf["ranking_prioridade"] = gdf["score_prioridade"].rank(ascending=False, method="min").astype(int)

    # Salva CSV dos 96 distritos
    out_cols = [
        "codigo_distrito_ibge",
        "distrito",
        "subprefeitura",
        "zona",
        "populacao_censo_2022",
        "populacao_estimada_2026",
        "area_km2",
        "densidade_demografica",
        "total_ubs",
        "ubs_turno_noturno",
        "ubs_vacinando",
        "pct_ubs_noturnas",
        "hab_por_ubs",
        "doses_aplicadas_mes",
        "doses_por_1000_hab",
        "doses_por_ubs",
        "score_prioridade",
        "faixa_prioridade",
        "ranking_prioridade",
        "top_vacinas_distrito",
    ]
    df_out = pd.DataFrame(gdf[out_cols]).sort_values("ranking_prioridade").reset_index(drop=True)
    geo_out = gdf[out_cols + ["geometry"]].copy()

    # Preserva colunas E2SFCA já calculadas (evita ocultação das abas avançadas ao rodar este script isolado)
    if CAPITAL_DISTRICTS_CSV.exists():
        prev_df = pd.read_csv(CAPITAL_DISTRICTS_CSV, encoding="utf-8")
        extra_cols = [c for c in prev_df.columns if c not in out_cols and c != "codigo_distrito_ibge"]
        if extra_cols and "codigo_distrito_ibge" in prev_df.columns:
            extra_sub = prev_df[["codigo_distrito_ibge"] + extra_cols].drop_duplicates(subset=["codigo_distrito_ibge"])
            df_out = df_out.merge(extra_sub, on="codigo_distrito_ibge", how="left")
            geo_out = geo_out.merge(extra_sub, on="codigo_distrito_ibge", how="left")

    df_out.to_csv(CAPITAL_DISTRICTS_CSV, index=False, encoding="utf-8")

    # Salva GeoJSON simplificado (~50m) para carregamento ultrarrápido no Folium/Plotly
    geo_out["geometry"] = geo_out["geometry"].simplify(tolerance=0.0003, preserve_topology=True)
    geo_out.to_file(CAPITAL_DISTRICTS_GEOJSON, driver="GeoJSON")

    # Salva UBS da Capital enriquecidas com distrito, subprefeitura e zona
    ubs_cols = [
        "codigo_cnes",
        "nome_fantasia",
        "tipo_unidade",
        "bairro",
        "logradouro",
        "numero",
        "telefone",
        "turno_atendimento",
        "atende_noite",
        "latitude",
        "longitude",
        "doses_aplicadas_mes",
        "top_vacinas_resumo",
        "codigo_distrito_ibge",
        "distrito",
        "subprefeitura",
        "zona",
    ]
    joined_valid[ubs_cols].to_csv(CAPITAL_UBS_CSV, index=False, encoding="utf-8")

    print("\n" + "=" * 78)
    print("RESUMO — CAPITAL DE SÃO PAULO (96 DISTRITOS ADMINISTRATIVOS)")
    print("=" * 78)
    print(f"Distritos processados:             {len(df_out)}")
    print(f"UBS alocadas nos distritos:        {len(joined_valid)} / {len(ubs_sp)}")
    print(f"Distritos sem nenhuma UBS SUS:     {(df_out['total_ubs'] == 0).sum()}")
    print(f"Distritos acima de 30k hab./UBS:   {(df_out['hab_por_ubs'] > 30000).sum()}")
    print(f"GeoJSON salvo ({CAPITAL_DISTRICTS_GEOJSON.stat().st_size/1e3:.0f} KB)")

    print("\nTop 10 distritos MAIS SOBRECARREGADOS (mais habitantes por UBS):")
    print(
        df_out.nlargest(10, "hab_por_ubs")[
            ["distrito", "zona", "populacao_estimada_2026", "total_ubs", "hab_por_ubs", "doses_por_1000_hab", "score_prioridade"]
        ].to_string(index=False)
    )

    print("\nTop 10 distritos PRIORITÁRIOS PARA INVESTIMENTO (Score 0–100):")
    print(
        df_out.head(10)[
            ["ranking_prioridade", "distrito", "zona", "populacao_estimada_2026", "total_ubs", "hab_por_ubs", "doses_por_1000_hab", "score_prioridade", "faixa_prioridade"]
        ].to_string(index=False)
    )

    print("\nResumo por Zona da Capital:")
    zona_agg = df_out.groupby("zona", as_index=False).agg(
        distritos=("distrito", "count"),
        pop_2026=("populacao_estimada_2026", "sum"),
        total_ubs=("total_ubs", "sum"),
        ubs_noturnas=("ubs_turno_noturno", "sum"),
        doses_mes=("doses_aplicadas_mes", "sum"),
    )
    zona_agg["hab_por_ubs"] = (zona_agg["pop_2026"] / zona_agg["total_ubs"]).round(0)
    zona_agg["doses_por_1k"] = (zona_agg["doses_mes"] / zona_agg["pop_2026"] * 1000).round(1)
    print(zona_agg.sort_values("hab_por_ubs", ascending=False).to_string(index=False))
    print("=" * 78)
    return df_out


if __name__ == "__main__":
    build_capital_analysis()
