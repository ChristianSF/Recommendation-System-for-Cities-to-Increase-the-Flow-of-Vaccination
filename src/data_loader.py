"""Camada de carregamento e cache dos dados processados (IBGE, CNES, PNI e GeoJSON)."""

from __future__ import annotations

import json
from typing import Any

import geopandas as gpd
import pandas as pd
import streamlit as st

from src.config import (
    CAPITAL_DEMAND_FILE,
    CAPITAL_DISTRICTS_FILE,
    CAPITAL_DISTRICTS_GEOJSON,
    CAPITAL_MCLP_EXTENDED_HOURS_FILE,
    CAPITAL_UBS_FILE,
    CAPITAL_VORONOI_GEOJSON,
    GEOJSON_FILE,
    IBGE_PYRAMID_FILE,
    LEGACY_SHAPEFILE,
    METADATA_FILE,
    MUNICIPIOS_FILE,
    PNI_HIST_DIR,
    PNI_UBS_VACCINES_FILE,
    PNI_VACCINES_FILE,
    UBS_FILE,
    WGS84_CRS,
)


from src.priority_index import compute_priority_index
from src.spatial_stats import MoranLisaResult, compute_moran_lisa


def processed_data_exists() -> bool:
    """Verifica se o pipeline ETL já gerou os arquivos processados."""
    return MUNICIPIOS_FILE.exists() and UBS_FILE.exists()


def capital_data_exists() -> bool:
    """Verifica se os dados intra-municipais dos 96 distritos da Capital já foram gerados."""
    return CAPITAL_DISTRICTS_FILE.exists() and CAPITAL_DISTRICTS_GEOJSON.exists() and CAPITAL_UBS_FILE.exists()


def capital_demand_exists() -> bool:
    """Verifica se a base de demanda por setor censitário (MCLP) da Capital já foi gerada."""
    return CAPITAL_DEMAND_FILE.exists()


@st.cache_data(show_spinner=False)
def load_capital_demand() -> pd.DataFrame:
    """Demanda por setor censitário IBGE 2022 da Capital (pop. 2026 e SUS-dependente, SIRGAS 2000)."""
    return pd.read_parquet(CAPITAL_DEMAND_FILE)


@st.cache_data(show_spinner=False)
def load_mclp_extended_hours_priority() -> pd.DataFrame:
    """Carrega (se existir) o Top 10 MCLP de UBS prioritárias para extensão de turno noturno na Capital."""
    if not CAPITAL_MCLP_EXTENDED_HOURS_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(CAPITAL_MCLP_EXTENDED_HOURS_FILE, encoding="utf-8", dtype={"codigo_cnes": str})
    if "codigo_cnes" in df.columns:
        df["codigo_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    return df


def capital_voronoi_exists() -> bool:
    """Verifica se o Voronoi ponderado por setores censitários da Capital já foi gerado."""
    return CAPITAL_VORONOI_GEOJSON.exists()


def ibge_pyramid_exists() -> bool:
    """Verifica se a tabela de pirâmide etária (IBGE Censo 2022 — Tabela 9514) já foi gerada."""
    return IBGE_PYRAMID_FILE.exists()


@st.cache_data(show_spinner=False)
def load_ibge_age_pyramid() -> pd.DataFrame:
    """Carrega a pirâmide etária quinquenal (Homens/Mulheres) dos 645 municípios de SP (IBGE 2022)."""
    if not IBGE_PYRAMID_FILE.exists():
        return pd.DataFrame(columns=["codigo_ibge", "ordem_faixa", "faixa_etaria", "homens", "mulheres", "total"])
    return pd.read_parquet(IBGE_PYRAMID_FILE)


@st.cache_data(show_spinner=False)
def load_municipios() -> pd.DataFrame:
    """Carrega a tabela unificada dos 645 municípios de SP com Índice de Prioridade Vacinal (IPV)."""
    df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
    df = compute_priority_index(df)
    return df.sort_values("municipio").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_ubs() -> pd.DataFrame:
    """Carrega as UBS e Postos de Saúde ativos no SUS em SP (CNES).

    Quando a base refinada da Capital (GeoSampa WFS) existe, substitui as coordenadas
    brutas do CNES pelas coordenadas corrigidas para as UBS do município de São Paulo.
    """
    df = pd.read_csv(UBS_FILE, encoding="utf-8", dtype={"codigo_cnes": str, "cep": str})
    df["codigo_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    df["atende_noite"] = df["atende_noite"].astype(bool)

    if CAPITAL_UBS_FILE.exists():
        cap = pd.read_csv(
            CAPITAL_UBS_FILE,
            encoding="utf-8",
            usecols=lambda c: c in {"codigo_cnes", "latitude", "longitude"},
            dtype={"codigo_cnes": str},
        )
        if {"codigo_cnes", "latitude", "longitude"}.issubset(cap.columns):
            cap["codigo_cnes"] = cap["codigo_cnes"].astype(str).str.zfill(7)
            cap = cap.dropna(subset=["latitude", "longitude"]).drop_duplicates(subset=["codigo_cnes"])
            lat_map = cap.set_index("codigo_cnes")["latitude"]
            lon_map = cap.set_index("codigo_cnes")["longitude"]
            matched = df["codigo_cnes"].isin(lat_map.index)
            if matched.any():
                df.loc[matched, "latitude"] = df.loc[matched, "codigo_cnes"].map(lat_map).astype(float)
                df.loc[matched, "longitude"] = df.loc[matched, "codigo_cnes"].map(lon_map).astype(float)

    return df


@st.cache_data(show_spinner=False)
def load_pni_vaccines() -> pd.DataFrame:
    """Carrega o detalhamento das principais vacinas aplicadas por município (PNI)."""
    if not PNI_VACCINES_FILE.exists():
        return pd.DataFrame(columns=["codigo_ibge_6", "vacina", "doses"])
    return pd.read_csv(PNI_VACCINES_FILE, encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_pni_ubs_vaccines() -> pd.DataFrame:
    """Carrega o detalhamento de doses por tipo de vacina aplicada em cada posto/UBS (CNES)."""
    if not PNI_UBS_VACCINES_FILE.exists():
        return pd.DataFrame(columns=["codigo_ibge_6", "codigo_cnes", "vacina", "doses"])
    return pd.read_csv(PNI_UBS_VACCINES_FILE, encoding="utf-8", dtype={"codigo_cnes": str})


@st.cache_data(show_spinner=False)
def load_sp_geometries() -> gpd.GeoDataFrame:
    """Carrega a malha municipal de SP em WGS84 (EPSG:4326)."""
    if GEOJSON_FILE.exists():
        gdf = gpd.read_file(GEOJSON_FILE)
        gdf["codigo_ibge"] = gdf["codigo_ibge"].astype(int)
        return gdf.to_crs(WGS84_CRS) if gdf.crs else gdf.set_crs(WGS84_CRS)

    # Fallback para shapefile legado caso o GeoJSON não esteja presente
    gdf = gpd.read_file(LEGACY_SHAPEFILE)
    gdf["codigo_ibge"] = gdf["CD_MUN"].astype(int)
    gdf["municipio"] = gdf["NM_MUN"].astype(str)
    gdf = gdf[["codigo_ibge", "municipio", "geometry"]]
    return gdf.to_crs(WGS84_CRS) if gdf.crs else gdf.set_crs(WGS84_CRS)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict[str, Any]:
    """Carrega metadados da última execução do ETL."""
    if not METADATA_FILE.exists():
        return {}
    return json.loads(METADATA_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_capital_districts() -> pd.DataFrame:
    """Carrega indicadores dos 96 distritos da Capital de São Paulo."""
    return pd.read_csv(CAPITAL_DISTRICTS_FILE, encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_capital_districts_geo() -> gpd.GeoDataFrame:
    """Carrega polígonos GeoJSON dos 96 distritos da Capital de São Paulo."""
    gdf = gpd.read_file(CAPITAL_DISTRICTS_GEOJSON)
    return gdf.to_crs(WGS84_CRS) if gdf.crs else gdf.set_crs(WGS84_CRS)


@st.cache_data(show_spinner=False)
def load_capital_ubs() -> pd.DataFrame:
    """Carrega UBS da Capital alocadas em seus respectivos distritos/zonas."""
    df = pd.read_csv(CAPITAL_UBS_FILE, encoding="utf-8", dtype={"codigo_cnes": str})
    df["atende_noite"] = df["atende_noite"].astype(bool)
    return df


@st.cache_data(show_spinner=False)
def load_capital_voronoi_geo() -> gpd.GeoDataFrame:
    """Carrega células de Voronoi das UBS da Capital ponderadas por setores censitários IBGE 2022."""
    gdf = gpd.read_file(CAPITAL_VORONOI_GEOJSON)
    return gdf.to_crs(WGS84_CRS) if gdf.crs else gdf.set_crs(WGS84_CRS)


@st.cache_data(show_spinner=False)
def load_sp_moran_lisa(metric_col: str, permutations: int = 999) -> tuple[gpd.GeoDataFrame, MoranLisaResult]:
    """Calcula (com cache) Moran's I Global e LISA Local nos 645 municípios de SP."""
    mun_df = load_municipios()
    geo_gdf = load_sp_geometries()[["codigo_ibge", "geometry"]].copy()
    merged = geo_gdf.merge(mun_df, on="codigo_ibge", how="inner").reset_index(drop=True)
    res = compute_moran_lisa(merged, value_col=metric_col, id_col="municipio", permutations=permutations)
    return merged, res


@st.cache_data(show_spinner=False)
def load_capital_moran_lisa(metric_col: str, permutations: int = 999) -> tuple[gpd.GeoDataFrame, MoranLisaResult]:
    """Calcula (com cache) Moran's I Global e LISA Local nos 96 distritos da Capital SP."""
    dist_gdf = load_capital_districts_geo().reset_index(drop=True)
    res = compute_moran_lisa(dist_gdf, value_col=metric_col, id_col="distrito", permutations=permutations)
    return dist_gdf, res


_PNI_HIST_EMPTY_COLUMNS: dict[str, list[str]] = {
    "municipios": [
        "ano", "mes", "codigo_ibge_6", "doses_total", "doses_residentes", "saldo_fluxo",
        "doses_sus", "doses_privado", "doses_rotina", "doses_campanha", "doses_especial",
        "doses_dia_util", "doses_fim_de_semana", "doses_0_4", "doses_5_11", "doses_12_17",
        "doses_18_59", "doses_60_mais", "doses_gestante_puerpera", "doses_d1",
        "doses_d2_d3", "doses_reforco", "doses_unica", "estabelecimentos_vacinando",
        "atraso_medio_rnds_dias",
    ],
    "ubs": [
        "ano", "mes", "codigo_ibge_6", "codigo_cnes", "natureza", "tipo_estabelecimento",
        "doses_total", "doses_rotina", "doses_campanha", "doses_fim_de_semana",
        "doses_0_4", "doses_5_11", "doses_12_17", "doses_18_59", "doses_60_mais",
        "doses_gestante_puerpera",
    ],
    "vacinas_mun": ["ano", "mes", "codigo_ibge_6", "vacina", "doses"],
    "vacinas_ubs": ["ano", "mes", "codigo_ibge_6", "codigo_cnes", "vacina", "doses"],
}


def pni_history_exists() -> bool:
    """Verifica se existe ao menos uma partição pronta no histórico PNI (2020–2026)."""
    mun_dir = PNI_HIST_DIR / "municipios"
    return mun_dir.exists() and any(mun_dir.rglob("*.parquet"))


def _read_partitioned_parquet(table_name: str, filters: list | None = None) -> pd.DataFrame:
    tbl_dir = PNI_HIST_DIR / table_name
    empty_cols = _PNI_HIST_EMPTY_COLUMNS.get(table_name, [])
    if not tbl_dir.exists():
        return pd.DataFrame(columns=empty_cols)
    files = sorted(tbl_dir.rglob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=empty_cols)
    frames = []
    for p in files:
        part = pd.read_parquet(p, filters=filters)
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame(columns=empty_cols)
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False, ttl=120)
def load_pni_hist_municipios() -> pd.DataFrame:
    """Carrega todas as partições ano/mês prontas da tabela histórica por município."""
    return _read_partitioned_parquet("municipios")


@st.cache_data(show_spinner=False, ttl=120)
def load_pni_hist_ubs() -> pd.DataFrame:
    """Carrega todas as partições ano/mês prontas da tabela histórica por posto (CNES)."""
    df = _read_partitioned_parquet("ubs")
    if not df.empty and "codigo_cnes" in df.columns:
        df["codigo_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    return df


@st.cache_data(show_spinner=False, ttl=120)
def load_pni_hist_vacinas_mun() -> pd.DataFrame:
    """Carrega todas as partições ano/mês prontas da tabela histórica vacina × município."""
    return _read_partitioned_parquet("vacinas_mun")


@st.cache_data(show_spinner=False, ttl=120)
def load_pni_hist_vacinas_ubs() -> pd.DataFrame:
    """Carrega todas as partições ano/mês prontas da tabela histórica vacina × posto (CNES)."""
    df = _read_partitioned_parquet("vacinas_ubs")
    if not df.empty and "codigo_cnes" in df.columns:
        df["codigo_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    return df


@st.cache_data(show_spinner=False, ttl=300)
def load_pni_hist_vacinas_for_ubs(codigo_cnes: str) -> pd.DataFrame:
    """Carrega o histórico de vacinas de uma única UBS usando filtro Parquet (evita carregar 2,6M+ linhas)."""
    cnes_7 = str(codigo_cnes).strip().zfill(7)
    cnes_unpadded = cnes_7.lstrip("0") or "0"
    candidates = sorted({cnes_7, cnes_unpadded})
    df = _read_partitioned_parquet("vacinas_ubs", filters=[("codigo_cnes", "in", candidates)])
    if not df.empty and "codigo_cnes" in df.columns:
        df["codigo_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    return df
