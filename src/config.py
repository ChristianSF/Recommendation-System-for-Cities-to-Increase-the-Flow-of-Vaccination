"""Configurações globais, caminhos e parâmetros técnicos do sistema."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_RAW_DIR = DATA_DIR / "raw"

# Arquivos processados (gerados por scripts/etl/update_data.py)
MUNICIPIOS_FILE = DATA_PROCESSED_DIR / "sp_municipios_indicadores.csv"
UBS_FILE = DATA_PROCESSED_DIR / "sp_ubs_cnes.csv"
PNI_VACCINES_FILE = DATA_PROCESSED_DIR / "sp_pni_vacinas.csv"
PNI_UBS_VACCINES_FILE = DATA_PROCESSED_DIR / "sp_pni_ubs_vacinas.csv"
IBGE_PYRAMID_FILE = DATA_PROCESSED_DIR / "sp_ibge_piramide_etaria.parquet"
GEOJSON_FILE = DATA_PROCESSED_DIR / "sp_municipios.geojson"
METADATA_FILE = DATA_PROCESSED_DIR / "metadata.json"

# Arquivos intra-municipais da Capital (96 Distritos de São Paulo)
CAPITAL_DISTRICTS_FILE = DATA_PROCESSED_DIR / "sp_capital_distritos.csv"
CAPITAL_DISTRICTS_GEOJSON = DATA_PROCESSED_DIR / "sp_capital_distritos.geojson"
CAPITAL_UBS_FILE = DATA_PROCESSED_DIR / "sp_capital_ubs_distrito.csv"
CAPITAL_VORONOI_GEOJSON = DATA_PROCESSED_DIR / "sp_capital_voronoi_ubs.geojson"
CAPITAL_DEMAND_FILE = DATA_PROCESSED_DIR / "sp_capital_demanda_setores.parquet"
CAPITAL_LOCATION_DIR = DATA_PROCESSED_DIR / "localizacao"
CAPITAL_MCLP_EXTENDED_HOURS_FILE = CAPITAL_LOCATION_DIR / "turno_estendido_p10_r1500.csv"

# Histórico particionado (ano/mes) do PNI 2020–2026 em Parquet
PNI_HIST_DIR = DATA_PROCESSED_DIR / "pni_historico"

# Fallback para shapefile legado caso o GeoJSON atualizado ainda não exista
LEGACY_SHAPEFILE = DATA_DIR / "SP_Municipios_2020.shp"

# Projeção métrica oficial para o Estado de São Paulo (SIRGAS 2000 / UTM zone 23S)
METRIC_CRS = "EPSG:31983"
WGS84_CRS = "EPSG:4326"

# Parâmetros de referência da Atenção Primária (Ministério da Saúde)
MS_WARNING_HAB_PER_UBS = 8_000
MS_MAX_HAB_PER_UBS = 12_000
MS_CRITICAL_HAB_PER_UBS = 18_000

# Configuração Gemini API
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]
