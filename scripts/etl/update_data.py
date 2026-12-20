"""Pipeline ETL para atualização de dados oficiais (IBGE, CNES e PNI) — Estado de SP.

Fontes oficiais utilizadas:
1. IBGE API v1/v3:
   - Localidades SP (645 municípios, regiões imediatas/intermediárias)
   - Tabela 4714 (Censo Demográfico 2022: população, área km², densidade demográfica)
   - Tabela 6579 (Estimativa Populacional 2026)
   - Tabela 5938 (PIB Municipal 2023)
   - Malha Geográfica v3 (GeoJSON dos municípios de SP)
2. Ministério da Saúde — CNES (OpenDataSUS S3):
   - cnes_estabelecimentos_csv.zip (UBS e Postos de Saúde ativos com atendimento SUS em SP)
3. Ministério da Saúde — PNI (OpenDataSUS S3):
   - vacinacao_<mes>_<ano>_csv.zip (Doses aplicadas de rotina/campanha do PNI agregadas por município de SP)

Uso:
    python scripts/etl/update_data.py
    python scripts/etl/update_data.py --pni-period out_2026
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

# Garante import do pacote src quando executado como script
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    GEOJSON_FILE,
    METADATA_FILE,
    MUNICIPIOS_FILE,
    PNI_VACCINES_FILE,
    UBS_FILE,
)

CNES_ZIP_URL = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/CNES/cnes_estabelecimentos_csv.zip"
PNI_ZIP_URL_TEMPLATE = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/PNI/csv/vacinacao_{period}_csv.zip"
IBGE_MALHA_SP_URL = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/estados/35"
    "?intrarregiao=municipio&formato=application/vnd.geo+json&qualidade=intermediaria"
)


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Baixa um arquivo com streaming e log de progresso."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0:
        print(f"  [cache] Reutilizando {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    print(f"  [download] Baixando {url} ...")
    t0 = time.time()
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=300, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        last_pct = -10
        with open(tmp_dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 20:
                        elapsed = max(time.time() - t0, 0.1)
                        speed = downloaded / 1e6 / elapsed
                        print(f"    -> {pct}% ({downloaded/1e6:.1f}/{total/1e6:.1f} MB | {speed:.1f} MB/s)")
                        last_pct = pct
    tmp_dest.replace(dest)

    elapsed = time.time() - t0
    print(f"  [ok] Salvo em {dest.name} ({dest.stat().st_size / 1e6:.1f} MB em {elapsed:.1f}s)")
    return dest


def _parse_ibge_series(json_data: list[dict], var_id: str, period: str) -> dict[int, float]:
    """Extrai dicionário {codigo_ibge_7: valor_float} de uma resposta da API de Agregados do IBGE."""
    result: dict[int, float] = {}
    for var_block in json_data:
        if str(var_block.get("id")) != str(var_id):
            continue
        for res in var_block.get("resultados", []):
            for item in res.get("series", []):
                loc_id = int(item["localidade"]["id"])
                val_str = item["serie"].get(str(period))
                if val_str not in (None, "", "-", "...", "X"):
                    try:
                        result[loc_id] = float(str(val_str).replace(",", "."))
                    except ValueError:
                        pass
    return result


def fetch_ibge_data() -> pd.DataFrame:
    """Coleta dados oficiais de todos os 645 municípios de SP na API do IBGE."""
    print("\n[1/4] Coletando indicadores municipais do IBGE (Censo 2022, Est. 2026, PIB 2023)...")

    # Localidades oficiais de SP
    r_loc = requests.get(
        "https://servicodados.ibge.gov.br/api/v1/localidades/estados/35/municipios",
        timeout=60,
    )
    r_loc.raise_for_status()
    loc_rows = []
    for m in r_loc.json():
        cod7 = int(m["id"])
        reg_imed = (m.get("regiao-imediata") or {}).get("nome", "")
        reg_inter = ((m.get("regiao-imediata") or {}).get("regiao-intermediaria") or {}).get("nome", "")
        loc_rows.append(
            {
                "codigo_ibge": cod7,
                "codigo_ibge_6": cod7 // 10,
                "municipio": m["nome"],
                "regiao_imediata": reg_imed,
                "regiao_intermediaria": reg_inter,
            }
        )
    df = pd.DataFrame(loc_rows).sort_values("municipio").reset_index(drop=True)

    # Tabela 4714 (Censo 2022: 93=Pop, 6318=Area km2, 614=Densidade)
    r_4714 = requests.get(
        "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93|6318|614?localidades=N6[N3[35]]",
        timeout=60,
    )
    r_4714.raise_for_status()
    d_4714 = r_4714.json()
    pop_2022 = _parse_ibge_series(d_4714, "93", "2022")
    area_km2 = _parse_ibge_series(d_4714, "6318", "2022")
    dens_2022 = _parse_ibge_series(d_4714, "614", "2022")

    # Tabela 6579 (Estimativa Populacional 2026: 9324)
    r_6579 = requests.get(
        "https://servicodados.ibge.gov.br/api/v3/agregados/6579/periodos/2026/variaveis/9324?localidades=N6[N3[35]]",
        timeout=60,
    )
    r_6579.raise_for_status()
    pop_2026 = _parse_ibge_series(r_6579.json(), "9324", "2026")

    # Tabela 5938 (PIB 2023 em R$ mil: 37)
    r_5938 = requests.get(
        "https://servicodados.ibge.gov.br/api/v3/agregados/5938/periodos/2023/variaveis/37?localidades=N6[N3[35]]",
        timeout=60,
    )
    r_5938.raise_for_status()
    pib_2023 = _parse_ibge_series(r_5938.json(), "37", "2023")

    df["populacao_censo_2022"] = df["codigo_ibge"].map(pop_2022).astype("Int64")
    df["populacao_estimada_2026"] = df["codigo_ibge"].map(pop_2026).astype("Int64")
    df["area_km2"] = df["codigo_ibge"].map(area_km2)
    df["densidade_demografica_2022"] = df["codigo_ibge"].map(dens_2022)
    df["densidade_demografica_2026"] = (df["populacao_estimada_2026"] / df["area_km2"]).round(2)
    df["pib_mil_reais_2023"] = df["codigo_ibge"].map(pib_2023)
    df["pib_per_capita_2023"] = ((df["pib_mil_reais_2023"] * 1000.0) / df["populacao_censo_2022"]).round(2)

    print(
        f"  [ok] IBGE carregado: {len(df)} municípios | "
        f"Pop 2022: {df['populacao_censo_2022'].sum():,} | "
        f"Pop Est 2026: {df['populacao_estimada_2026'].sum():,}"
    )
    return df


def fetch_ibge_geojson(ibge_df: pd.DataFrame) -> None:
    """Baixa a malha municipal oficial de SP (IBGE v3 GeoJSON) e enriquece com nomes."""
    print("\n[2/4] Baixando malha geográfica de SP (IBGE API v3 GeoJSON)...")
    r = requests.get(IBGE_MALHA_SP_URL, timeout=90)
    r.raise_for_status()
    gdf = gpd.read_file(io.BytesIO(r.content))

    # A API de Malhas v3 retorna a coluna 'codarea' com o código IBGE de 7 dígitos
    if "codarea" in gdf.columns:
        gdf["codigo_ibge"] = gdf["codarea"].astype(int)
    elif "CD_MUN" in gdf.columns:
        gdf["codigo_ibge"] = gdf["CD_MUN"].astype(int)

    name_map = ibge_df.set_index("codigo_ibge")["municipio"].to_dict()
    gdf["municipio"] = gdf["codigo_ibge"].map(name_map)
    gdf = gdf[["codigo_ibge", "municipio", "geometry"]].set_crs("EPSG:4326", allow_override=True)

    GEOJSON_FILE.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(GEOJSON_FILE, driver="GeoJSON")
    print(f"  [ok] Malha salva em {GEOJSON_FILE.name} ({len(gdf)} polígonos, {GEOJSON_FILE.stat().st_size/1e6:.2f} MB)")


def process_cnes_ubs(force_download: bool = False) -> pd.DataFrame:
    """Baixa e filtra UBS e Postos de Saúde ativos com atendimento SUS em SP (CNES)."""
    print("\n[3/4] Processando CNES (UBS e Postos de Saúde ativos no SUS em SP)...")
    cnes_zip = download_file(CNES_ZIP_URL, DATA_RAW_DIR / "cnes_estabelecimentos_csv.zip", force=force_download)

    usecols = [
        "CO_CNES",
        "CO_UF",
        "CO_IBGE",
        "NO_FANTASIA",
        "TP_UNIDADE",
        "NO_LOGRADOURO",
        "NU_ENDERECO",
        "NO_BAIRRO",
        "CO_CEP",
        "NU_TELEFONE",
        "NU_LATITUDE",
        "NU_LONGITUDE",
        "DS_TURNO_ATENDIMENTO",
        "CO_MOTIVO_DESAB",
        "CO_AMBULATORIAL_SUS",
    ]

    with zipfile.ZipFile(cnes_zip) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, sep=";", encoding="latin1", usecols=usecols, low_memory=False)

    # Filtra SP, ativos, Posto de Saúde (1) ou Centro de Saúde/UBS (2), atendimento SUS
    sp_ubs = df[
        (df["CO_UF"] == 35)
        & (df["CO_MOTIVO_DESAB"].isna())
        & (df["TP_UNIDADE"].isin([1, 2]))
        & (df["CO_AMBULATORIAL_SUS"] == "SIM")
    ].copy()

    # Converte coordenadas com segurança
    sp_ubs["latitude"] = pd.to_numeric(sp_ubs["NU_LATITUDE"].astype(str).str.replace(",", "."), errors="coerce")
    sp_ubs["longitude"] = pd.to_numeric(sp_ubs["NU_LONGITUDE"].astype(str).str.replace(",", "."), errors="coerce")

    # Zera coordenadas inválidas (0,0 ou fora do bounding box aproximado de SP)
    invalid_coord = ~(
        sp_ubs["latitude"].between(-26.0, -19.0) & sp_ubs["longitude"].between(-54.0, -43.0)
    )
    sp_ubs.loc[invalid_coord, ["latitude", "longitude"]] = np.nan

    turno_upper = sp_ubs["DS_TURNO_ATENDIMENTO"].fillna("").str.upper()
    sp_ubs["atende_noite"] = turno_upper.str.contains("NOITE|24 HORAS", regex=True)

    tipo_map = {1: "Posto de Saúde", 2: "Centro de Saúde / UBS"}
    out = pd.DataFrame(
        {
            "codigo_cnes": sp_ubs["CO_CNES"].astype(str).str.zfill(7),
            "codigo_ibge_6": sp_ubs["CO_IBGE"].astype(int),
            "nome_fantasia": sp_ubs["NO_FANTASIA"].fillna("SEM NOME").astype(str).str.strip(),
            "tipo_unidade": sp_ubs["TP_UNIDADE"].map(tipo_map),
            "logradouro": sp_ubs["NO_LOGRADOURO"].fillna("").astype(str).str.strip(),
            "numero": sp_ubs["NU_ENDERECO"].fillna("").astype(str).str.strip(),
            "bairro": sp_ubs["NO_BAIRRO"].fillna("").astype(str).str.strip(),
            "cep": sp_ubs["CO_CEP"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8),
            "telefone": sp_ubs["NU_TELEFONE"].fillna("").astype(str).str.strip(),
            "turno_atendimento": sp_ubs["DS_TURNO_ATENDIMENTO"].fillna("Não informado").astype(str).str.strip(),
            "atende_noite": sp_ubs["atende_noite"],
            "latitude": sp_ubs["latitude"],
            "longitude": sp_ubs["longitude"],
        }
    ).reset_index(drop=True)

    UBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(UBS_FILE, index=False, encoding="utf-8")

    n_valid = int(out["latitude"].notna().sum())
    n_night = int(out["atende_noite"].sum())
    print(
        f"  [ok] CNES SP processado: {len(out):,} UBS/Postos SUS ativos | "
        f"Georreferenciadas válidas: {n_valid:,} ({n_valid/len(out)*100:.1f}%) | "
        f"Turno noturno/24h: {n_night:,}"
    )
    return out


def _detect_col(columns: list[str], candidates: list[str]) -> str | None:
    """Encontra a primeira coluna existente (case-insensitive) dentre uma lista de candidatas."""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def process_pni_vaccination(period: str = "out_2026", force_download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Baixa e agrega doses aplicadas do PNI (Ministério da Saúde) para municípios de SP em streaming."""
    print(f"\n[4/4] Processando PNI — Doses Aplicadas ({period}) em streaming (baixo uso de RAM)...")
    pni_url = PNI_ZIP_URL_TEMPLATE.format(period=period)
    pni_zip = download_file(pni_url, DATA_RAW_DIR / f"vacinacao_{period}_csv.zip", force=force_download)

    t0 = time.time()
    with zipfile.ZipFile(pni_zip) as z:
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"Nenhum arquivo CSV encontrado em {pni_zip.name}")
        csv_name = csv_names[0]
        print(f"  [info] Arquivo interno: {csv_name}")

        # Inspeciona cabeçalho e separador na primeira linha
        with z.open(csv_name) as f_head:
            first_line = f_head.readline().decode("latin1", errors="ignore").strip()
        sep = ";" if first_line.count(";") >= first_line.count(",") else ","
        header_cols = [c.strip().strip('"') for c in first_line.split(sep)]
        print(f"  [info] Separador='{sep}' | Total de colunas={len(header_cols)}")

        col_uf_estab = _detect_col(header_cols, ["sg_uf_estabelecimento", "sigla_uf_estabelecimento", "estabelecimento_uf"])
        col_mun_estab = _detect_col(header_cols, ["co_municipio_estabelecimento", "codigo_municipio_estabelecimento", "estabelecimento_municipio_codigo"])
        col_uf_pac = _detect_col(header_cols, ["sg_uf_paciente", "sigla_uf_paciente", "paciente_endereco_uf"])
        col_mun_pac = _detect_col(header_cols, ["co_municipio_paciente", "codigo_municipio_paciente", "paciente_endereco_coibgemunicipio"])
        col_cnes = _detect_col(header_cols, ["co_cnes_estabelecimento", "codigo_cnes_estabelecimento", "estabelecimento_valor"])
        col_vacina = _detect_col(header_cols, ["sg_imunobiologico", "ds_nome", "ds_vacina", "descricao_vacina", "vacina_nome", "co_vacina"])
        col_estrategia = _detect_col(header_cols, ["no_estrategia", "ds_estrategia_vacinacao", "descricao_estrategia_vacinacao", "co_estrategia_vacinacao"])
        col_status = _detect_col(header_cols, ["st_documento", "status_documento"])
        col_deletado = _detect_col(header_cols, ["dt_deletado_rnds", "data_deletado_rnds"])

        usecols = [c for c in [col_uf_estab, col_mun_estab, col_uf_pac, col_mun_pac, col_cnes, col_vacina, col_estrategia, col_status, col_deletado] if c]
        print(f"  [info] Colunas selecionadas: {usecols}")

        doses_local: Counter[int] = Counter()
        doses_resid: Counter[int] = Counter()
        doses_rotina: Counter[int] = Counter()
        doses_campanha: Counter[int] = Counter()
        doses_especial: Counter[int] = Counter()
        cnes_por_mun: dict[int, set[str]] = defaultdict(set)
        vacinas_por_mun: dict[int, Counter[str]] = defaultdict(Counter)

        total_rows_br = 0
        total_rows_sp = 0
        chunk_idx = 0

        with z.open(csv_name) as f:
            reader = pd.read_csv(
                f,
                sep=sep,
                encoding="latin1",
                usecols=usecols,
                dtype=str,
                chunksize=300_000,
                on_bad_lines="skip",
            )
            for chunk in reader:
                chunk_idx += 1
                total_rows_br += len(chunk)

                # Ignora registros deletados se a coluna existir
                if col_deletado and col_deletado in chunk.columns:
                    chunk = chunk[chunk[col_deletado].isna() | (chunk[col_deletado].str.strip() == "")]

                # 1) Doses por município do ESTABELECIMENTO (capacidade/fluxo local em SP)
                if col_mun_estab:
                    m_est = chunk[col_mun_estab].fillna("").str.strip()
                    mask_sp_est = m_est.str.startswith("35") & (m_est.str.len() >= 6)
                elif col_uf_estab:
                    mask_sp_est = chunk[col_uf_estab].fillna("").str.upper() == "SP"
                else:
                    mask_sp_est = pd.Series(False, index=chunk.index)

                sp_est = chunk[mask_sp_est]
                if not sp_est.empty and col_mun_estab:
                    total_rows_sp += len(sp_est)
                    mun_codes = sp_est[col_mun_estab].fillna("").str.strip().str.slice(0, 6)
                    vc_local = mun_codes.value_counts()
                    for m_str, cnt in vc_local.items():
                        if m_str.isdigit():
                            doses_local[int(m_str)] += int(cnt)

                    # Estabelecimentos únicos vacinando por município
                    if col_cnes:
                        pairs = sp_est[[col_mun_estab, col_cnes]].dropna().drop_duplicates()
                        for m_raw, cnes_raw in zip(pairs[col_mun_estab], pairs[col_cnes]):
                            m_str = str(m_raw).strip()[:6]
                            if m_str.isdigit():
                                cnes_por_mun[int(m_str)].add(str(cnes_raw).strip())

                    # Estratégia de vacinação (Rotina vs Campanha vs Especial)
                    if col_estrategia:
                        est_vals = sp_est[col_estrategia].fillna("").str.strip().str.upper()
                        for label_mask, target_counter in [
                            (est_vals.str.contains("ROTINA", na=False), doses_rotina),
                            (est_vals.str.contains("CAMPANHA|INTENSIF|MULTIVACIN", na=False), doses_campanha),
                            (est_vals.str.contains("ESPECIAL|BLOQUEIO|SOROTERAP", na=False), doses_especial),
                        ]:
                            sub_m = mun_codes[label_mask]
                            if not sub_m.empty:
                                for m_str, cnt in sub_m.value_counts().items():
                                    if m_str.isdigit():
                                        target_counter[int(m_str)] += int(cnt)

                    # Contagem por vacina em cada município
                    if col_vacina:
                        vac_df = pd.DataFrame({"m": mun_codes.values, "v": sp_est[col_vacina].fillna("Não especificada").str.strip().values})
                        for (m_str, v_name), cnt in vac_df.value_counts().items():
                            if m_str.isdigit():
                                vacinas_por_mun[int(m_str)][str(v_name)] += int(cnt)

                # 2) Doses por município de RESIDÊNCIA do paciente em SP
                if col_mun_pac:
                    m_pac = chunk[col_mun_pac].fillna("").str.strip()
                    mask_sp_pac = m_pac.str.startswith("35") & (m_pac.str.len() >= 6)
                    if mask_sp_pac.any():
                        for m_str, cnt in m_pac[mask_sp_pac].str.slice(0, 6).value_counts().items():
                            if m_str.isdigit():
                                doses_resid[int(m_str)] += int(cnt)

                if chunk_idx % 10 == 0:
                    print(f"    -> Processados {total_rows_br:,} registros BR ({total_rows_sp:,} SP) em {time.time()-t0:.1f}s...")

    print(
        f"  [ok] PNI ({period}) agregado em {time.time()-t0:.1f}s | "
        f"Total BR: {total_rows_br:,} doses | Total SP (local): {total_rows_sp:,} doses | "
        f"Municípios SP com registro: {len(doses_local)}"
    )

    all_muns = sorted(set(doses_local.keys()) | set(doses_resid.keys()))
    pni_mun_rows = []
    for m6 in all_muns:
        pni_mun_rows.append(
            {
                "codigo_ibge_6": m6,
                "doses_aplicadas_mes": doses_local.get(m6, 0),
                "doses_residentes_mes": doses_resid.get(m6, 0),
                "doses_rotina_mes": doses_rotina.get(m6, 0),
                "doses_campanha_mes": doses_campanha.get(m6, 0),
                "doses_especial_mes": doses_especial.get(m6, 0),
                "estabelecimentos_vacinando": len(cnes_por_mun.get(m6, set())),
            }
        )
    pni_mun_df = pd.DataFrame(pni_mun_rows)

    # Top 15 vacinas por município
    vac_rows = []
    for m6, counter in vacinas_por_mun.items():
        for vac_name, cnt in counter.most_common(15):
            vac_rows.append({"codigo_ibge_6": m6, "vacina": vac_name, "doses": cnt})
    pni_vac_df = pd.DataFrame(vac_rows)
    pni_vac_df.to_csv(PNI_VACCINES_FILE, index=False, encoding="utf-8")

    pni_stats = {
        "period": period,
        "source_url": pni_url,
        "total_rows_br": int(total_rows_br),
        "total_doses_sp_local": int(sum(doses_local.values())),
        "total_doses_sp_residentes": int(sum(doses_resid.values())),
        "municipios_sp_com_doses": int(len(doses_local)),
        "vaccine_column_used": col_vacina,
    }
    return pni_mun_df, pni_vac_df, pni_stats


def build_unified_dataset(
    ibge_df: pd.DataFrame,
    ubs_df: pd.DataFrame,
    pni_mun_df: pd.DataFrame,
    pni_stats: dict,
) -> pd.DataFrame:
    """Consolida IBGE + CNES + PNI em uma tabela única de indicadores municipais de SP."""
    print("\n[Consolidação] Unificando indicadores municipais (IBGE + CNES + PNI)...")

    ubs_agg = (
        ubs_df.groupby("codigo_ibge_6", as_index=False)
        .agg(
            total_ubs_cnes=("codigo_cnes", "count"),
            ubs_georreferenciadas=("latitude", lambda s: int(s.notna().sum())),
            ubs_turno_noturno=("atende_noite", "sum"),
        )
    )
    ubs_agg["ubs_turno_noturno"] = ubs_agg["ubs_turno_noturno"].astype(int)

    merged = (
        ibge_df.merge(ubs_agg, on="codigo_ibge_6", how="left")
        .merge(pni_mun_df, on="codigo_ibge_6", how="left")
    )

    int_fill_cols = [
        "total_ubs_cnes",
        "ubs_georreferenciadas",
        "ubs_turno_noturno",
        "doses_aplicadas_mes",
        "doses_residentes_mes",
        "doses_rotina_mes",
        "doses_campanha_mes",
        "doses_especial_mes",
        "estabelecimentos_vacinando",
    ]
    for col in int_fill_cols:
        merged[col] = merged[col].fillna(0).astype(int)

    pop = merged["populacao_estimada_2026"].astype(float)
    merged["hab_por_ubs"] = np.where(merged["total_ubs_cnes"] > 0, (pop / merged["total_ubs_cnes"]).round(1), np.nan)
    merged["pct_ubs_noturnas"] = np.where(
        merged["total_ubs_cnes"] > 0,
        (merged["ubs_turno_noturno"] / merged["total_ubs_cnes"] * 100.0).round(1),
        0.0,
    )
    merged["doses_por_1000_hab"] = np.where(pop > 0, (merged["doses_aplicadas_mes"] / pop * 1000.0).round(2), 0.0)
    merged["doses_residentes_por_1000_hab"] = np.where(pop > 0, (merged["doses_residentes_mes"] / pop * 1000.0).round(2), 0.0)
    merged["doses_por_ubs_ativa"] = np.where(
        merged["estabelecimentos_vacinando"] > 0,
        (merged["doses_aplicadas_mes"] / merged["estabelecimentos_vacinando"]).round(1),
        0.0,
    )
    merged["saldo_fluxo_doses"] = merged["doses_aplicadas_mes"] - merged["doses_residentes_mes"]
    merged["pct_doses_rotina"] = np.where(
        merged["doses_aplicadas_mes"] > 0,
        (merged["doses_rotina_mes"] / merged["doses_aplicadas_mes"] * 100.0).round(1),
        0.0,
    )

    # Ranking estadual de fluxo vacinal (doses aplicadas por 1.000 hab)
    merged["ranking_sp_fluxo"] = merged["doses_por_1000_hab"].rank(ascending=False, method="min").astype(int)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Preserva colunas ANS e IBGE Pirâmide Etária já enriquecidas ao reexecutar apenas o ETL base
    if MUNICIPIOS_FILE.exists():
        prev_mun = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
        preserved_cols = [
            c
            for c in (
                "beneficiarios_ans_med",
                "beneficiarios_ans_odonto",
                "cobertura_privada_ans_bruta_pct",
                "cobertura_privada_ans_pct",
                "populacao_sus_dependente",
                "hab_sus_por_ubs",
                "pop_0_4_2022",
                "pop_5_11_2022",
                "pop_12_17_2022",
                "pop_18_59_2022",
                "pop_60_mais_2022",
                "pop_0_14_2022",
                "pop_0_4_2026",
                "pop_5_11_2026",
                "pop_12_17_2026",
                "pop_18_59_2026",
                "pop_60_mais_2026",
                "pct_pop_0_4",
                "pct_pop_0_14",
                "pct_pop_60_mais",
                "indice_envelhecimento",
                "doses_0_4_por_1000_criancas",
                "doses_5_11_por_1000",
                "doses_12_17_por_1000",
                "doses_18_59_por_1000",
                "doses_60_mais_por_1000_idosos",
            )
            if c in prev_mun.columns and c not in merged.columns
        ]
        if preserved_cols and "codigo_ibge" in prev_mun.columns:
            merged = merged.merge(prev_mun[["codigo_ibge"] + preserved_cols], on="codigo_ibge", how="left")
    merged.to_csv(MUNICIPIOS_FILE, index=False, encoding="utf-8")

    prev_meta = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    sources = dict(prev_meta.get("sources", {}))
    sources.update(
        {
            "ibge_censo_2022": "https://servicodados.ibge.gov.br/api/v3/agregados/4714",
            "ibge_populacao_2026": "https://servicodados.ibge.gov.br/api/v3/agregados/6579",
            "ibge_pib_2023": "https://servicodados.ibge.gov.br/api/v3/agregados/5938",
            "ibge_malha_sp": IBGE_MALHA_SP_URL,
            "cnes_ms": CNES_ZIP_URL,
            "pni_ms": pni_stats["source_url"],
        }
    )
    metadata = {
        **prev_meta,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_municipios_sp": int(len(merged)),
        "total_populacao_sp_2026": int(merged["populacao_estimada_2026"].sum()),
        "total_ubs_sus_sp": int(merged["total_ubs_cnes"].sum()),
        "total_ubs_noturnas_sp": int(merged["ubs_turno_noturno"].sum()),
        "pni": pni_stats,
        "sources": sources,
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [ok] Tabela unificada salva em {MUNICIPIOS_FILE.name} ({len(merged)} linhas, {len(merged.columns)} colunas)")
    print(f"  [ok] Metadados salvos em {METADATA_FILE.name}")
    return merged


def print_summary(df: pd.DataFrame, pni_vac_df: pd.DataFrame) -> None:
    """Exibe um resumo executivo dos resultados do ETL."""
    print("\n" + "=" * 72)
    print("RESUMO EXECUTIVO DO ETL — ESTADO DE SÃO PAULO")
    print("=" * 72)
    print(f"Municípios processados:          {len(df)}")
    print(f"População Censo 2022:            {df['populacao_censo_2022'].sum():,}")
    print(f"População Estimada 2026:         {df['populacao_estimada_2026'].sum():,}")
    print(f"UBS/Postos SUS ativos (CNES):    {df['total_ubs_cnes'].sum():,}")
    print(f"UBS com turno noturno / 24h:     {df['ubs_turno_noturno'].sum():,}")
    print(f"Média estadual hab./UBS:         {df['populacao_estimada_2026'].sum() / max(df['total_ubs_cnes'].sum(), 1):,.0f}")
    print(f"Cidades acima de 12k hab./UBS:   {(df['hab_por_ubs'] > 12000).sum()}")
    print(f"Total doses PNI aplicadas (SP):  {df['doses_aplicadas_mes'].sum():,}")
    print(f"Mediana doses/1.000 hab.:        {df['doses_por_1000_hab'].median():.2f}")

    print("\nTop 5 municípios por volume de doses aplicadas no mês:")
    top_vol = df.nlargest(5, "doses_aplicadas_mes")[["municipio", "populacao_estimada_2026", "total_ubs_cnes", "doses_aplicadas_mes", "doses_por_1000_hab"]]
    print(top_vol.to_string(index=False))

    print("\nTop 5 municípios por ritmo vacinal (doses / 1.000 hab.):")
    top_rate = df.nlargest(5, "doses_por_1000_hab")[["municipio", "populacao_estimada_2026", "total_ubs_cnes", "doses_aplicadas_mes", "doses_por_1000_hab"]]
    print(top_rate.to_string(index=False))

    if not pni_vac_df.empty:
        print("\nTop 10 vacinas mais aplicadas em SP no período:")
        top_v = pni_vac_df.groupby("vacina")["doses"].sum().nlargest(10)
        for v, cnt in top_v.items():
            print(f"  - {v}: {cnt:,}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="ETL de dados oficiais (IBGE, CNES, PNI) para SP.")
    parser.add_argument("--pni-period", default="out_2026", help="Período do PNI no S3 (ex: out_2026, set_2026, nov_2026)")
    parser.add_argument("--force-download", action="store_true", help="Força re-download dos arquivos ZIP brutos")
    args = parser.parse_args()

    t_start = time.time()
    ibge_df = fetch_ibge_data()
    fetch_ibge_geojson(ibge_df)
    ubs_df = process_cnes_ubs(force_download=args.force_download)
    pni_mun_df, pni_vac_df, pni_stats = process_pni_vaccination(period=args.pni_period, force_download=args.force_download)
    unified_df = build_unified_dataset(ibge_df, ubs_df, pni_mun_df, pni_stats)
    print_summary(unified_df, pni_vac_df)

    from scripts.etl.enrich_data import enrich_municipios

    enrich_municipios(force_siconfi=args.force_download, pni_period=args.pni_period)
    print(f"\nETL completo concluído com sucesso em {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
