"""Enriquecimento socioeconômico, fiscal, epidemiológico e por posto (UBS) — SP.

Adiciona a `data/processed/sp_municipios_indicadores.csv`:
1. Socioeconômico:
   - IDHM (PNUD / Censo 2010)
   - Taxa de Alfabetização >= 15 anos (IBGE Censo 2022 — Tabela 9543)
2. Finanças Públicas (Tesouro Nacional — SICONFI DCA 2025, fallback 2024):
   - Investimento em Saúde total e per capita (Função 10)
   - Investimento em Atenção Básica total e per capita (Subfunção 10.301)
   - Investimento em Educação total e per capita (Função 12)
   - % do orçamento municipal em Saúde e Educação
3. Vigilância Epidemiológica — Doenças Imunopreveníveis (OpenDataSUS / S3):
   - SRAG 2026 (SIVEP-Gripe): Total, Influenza, COVID-19, VSR, Óbitos e taxa / 100k hab.
   - Dengue 2026 (SINAN): Casos prováveis/confirmados (excl. descartados) e taxa / 100k hab.
   - Febre Amarela 2024–2026 (MS): Casos humanos e Epizootias em primatas (alerta precoce)
   - RIPSA Morbidade (Dimensão 1 — Casos): Doença Meningocócica, Meningite não meningocócica,
     Sarampo, Difteria, Tétano Acidental, Tétano Neonatal, Rubéola e Raiva Humana
   - RIPSA Morbidade (Dimensão 2 — Taxas / 100k hab.): Hepatite B e Tuberculose (BCG)
4. Detalhamento de Vacinas por Posto/UBS (PNI × CNES):
   - Gera `data/processed/sp_pni_ubs_vacinas.csv` (doses por tipo de vacina em cada CNES de SP)
   - Enriquece `data/processed/sp_ubs_cnes.csv` com `doses_aplicadas_mes` e `top_vacinas_resumo`

Uso:
    python scripts/etl/enrich_data.py
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DATA_DIR,
    DATA_RAW_DIR,
    METADATA_FILE,
    MUNICIPIOS_FILE,
    PNI_UBS_VACCINES_FILE,
    UBS_FILE,
)

LEGACY_IBGE_FILE = DATA_DIR / "final_novo_ibge_sp.csv"
SICONFI_CACHE_FILE = DATA_RAW_DIR / "siconfi_sp_dca.csv"

SRAG_2026_URL = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2026/INFLUD26-23-11-2026.parquet"
DENGUE_2026_URL = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SINAN/Dengue/parquet/DENGBR26.parquet.zip"
FA_HUMANOS_URL = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/Febre+Amarela/fa_casoshumanos_1994-2026.csv"
FA_EPIZ_URL = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/Febre+Amarela/fa_epizpnh_1994-2026.csv"

# RIPSA Morbidade — Doenças Imunopreveníveis
RIPSA_COUNT_SOURCES = [
    ("meningococica_casos_2025", "ripsa_meningococica.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa015mb.csv.zip"),
    ("meningite_nao_meningo_casos_2025", "ripsa_meningite_nao_meningo.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa016mb.csv.zip"),
    ("sarampo_casos_2025", "ripsa_sarampo.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa008mb.csv.zip"),
    ("difteria_casos_2025", "ripsa_difteria.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa007mb.csv.zip"),
    ("tetano_acidental_casos_2025", "ripsa_tetano.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa010mb.csv.zip"),
    ("tetano_neonatal_casos_2025", "ripsa_tetano_neonatal.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa009mb.csv.zip"),
    ("rubeola_casos_2025", "ripsa_rubeola.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa018mb.csv.zip"),
    ("raiva_humana_casos_2025", "ripsa_raiva.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/ripsa002mb.csv.zip"),
]

RIPSA_RATE_SOURCES = [
    ("hepatite_b_taxa_100k_2024", "ripsa_hepatite_b.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/mgdi_ms_es1.csv.zip"),
    ("tuberculose_taxa_100k_2024", "ripsa_tuberculose.csv.zip", "https://demas-dados-abertos.s3.amazonaws.com/csv/mgdi_ms_toj.csv.zip"),
]


def _download_cached(url: str, filename: str, force: bool = False) -> Path:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_RAW_DIR / filename
    if dest.exists() and not force and dest.stat().st_size > 0:
        return dest
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    r = requests.get(url, timeout=180, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    tmp_dest.write_bytes(r.content)
    tmp_dest.replace(dest)
    return dest


def fetch_socioeconomic(df_base: pd.DataFrame) -> pd.DataFrame:
    """Coleta IDHM (Censo 2010) + Taxa de Alfabetização (IBGE Censo 2022 Tabela 9543)."""
    print("\n[1/4] Coletando dados socioeconômicos (IDHM 2010 + Alfabetização IBGE Censo 2022)...")

    url_9543 = "https://servicodados.ibge.gov.br/api/v3/agregados/9543/periodos/2022/variaveis/2513?localidades=N6[N3[35]]"
    r = requests.get(url_9543, timeout=60)
    r.raise_for_status()
    alfab_map: dict[int, float] = {}
    for item in r.json()[0]["resultados"][0]["series"]:
        cod7 = int(item["localidade"]["id"])
        val = item["serie"].get("2022")
        if val not in (None, "", "-", "..."):
            alfab_map[cod7] = float(str(val).replace(",", "."))

    idhm_map: dict[int, float] = {}
    if LEGACY_IBGE_FILE.exists():
        leg = pd.read_csv(LEGACY_IBGE_FILE)
        for _, row in leg.iterrows():
            try:
                cod7 = int(row["Codigo_IBGE"])
                raw_idhm = float(str(row["IDHM"]).replace(",", "."))
                idhm_val = raw_idhm / 1000.0 if raw_idhm > 1.0 else raw_idhm
                if 0.0 < idhm_val <= 1.0:
                    idhm_map[cod7] = round(idhm_val, 3)
            except (ValueError, TypeError):
                continue

    out = pd.DataFrame({"codigo_ibge": df_base["codigo_ibge"].values})
    out["idhm_2010"] = out["codigo_ibge"].map(idhm_map)
    out["taxa_alfabetizacao_2022"] = out["codigo_ibge"].map(alfab_map)

    print(
        f"  [ok] IDHM: {out['idhm_2010'].notna().sum()}/645 (mediana={out['idhm_2010'].median():.3f}) | "
        f"Alfabetização 2022: {out['taxa_alfabetizacao_2022'].notna().sum()}/645 (mediana={out['taxa_alfabetizacao_2022'].median():.2f}%)"
    )
    return out


def _fetch_siconfi_city(cod_ibge: int, session: requests.Session) -> dict:
    """Consulta DCA Anexo I-E (Despesas por Função) no SICONFI para um município (2025, fallback 2024)."""
    for ano in (2025, 2024):
        url = (
            f"https://apidatalake.tesouro.gov.br/ords/siconfi/tt/dca"
            f"?an_exercicio={ano}&no_anexo=DCA-Anexo%20I-E&id_ente={cod_ibge}"
        )
        for attempt in range(3):
            try:
                r = session.get(url, timeout=20)
                if r.status_code == 429:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                if not r.ok:
                    break
                items = r.json().get("items", [])
                if not items:
                    break

                def _extract_col(col_name: str) -> dict[str, float]:
                    vals: dict[str, float] = {}
                    for it in items:
                        if it.get("coluna") != col_name:
                            continue
                        conta = str(it.get("conta", "")).strip()
                        val = it.get("valor")
                        if val is None:
                            continue
                        fval = float(val)
                        if conta == "Despesas Exceto Intraorçamentárias":
                            vals["total"] = fval
                        elif conta.startswith("10 - "):
                            vals["saude"] = fval
                        elif conta.startswith("10.301 - "):
                            vals["atencao_basica"] = fval
                        elif conta.startswith("10.305 - "):
                            vals["vigilancia_epi"] = fval
                        elif conta.startswith("12 - "):
                            vals["educacao"] = fval
                    return vals

                vals = _extract_col("Despesas Liquidadas")
                if not vals.get("saude") and not vals.get("educacao"):
                    vals = _extract_col("Despesas Empenhadas")

                if vals.get("saude") or vals.get("educacao"):
                    return {
                        "codigo_ibge": cod_ibge,
                        "ano_siconfi": ano,
                        "despesa_total_mun": vals.get("total", np.nan),
                        "investimento_saude_total": vals.get("saude", np.nan),
                        "investimento_atencao_basica": vals.get("atencao_basica", np.nan),
                        "investimento_vigilancia_epi": vals.get("vigilancia_epi", np.nan),
                        "investimento_educacao_total": vals.get("educacao", np.nan),
                    }
                break
            except Exception:
                time.sleep(0.5 * (attempt + 1))

    return {
        "codigo_ibge": cod_ibge,
        "ano_siconfi": np.nan,
        "despesa_total_mun": np.nan,
        "investimento_saude_total": np.nan,
        "investimento_atencao_basica": np.nan,
        "investimento_vigilancia_epi": np.nan,
        "investimento_educacao_total": np.nan,
    }


def fetch_siconfi_all(codigos_ibge: list[int], force: bool = False) -> pd.DataFrame:
    """Coleta investimentos em Saúde e Educação (SICONFI DCA 2025/2024) para todos os 645 municípios de SP."""
    print("\n[2/4] Coletando investimentos em Saúde e Educação (Tesouro Nacional / SICONFI DCA 2025/2024)...")
    if SICONFI_CACHE_FILE.exists() and not force:
        cached = pd.read_csv(SICONFI_CACHE_FILE)
        if len(cached) == len(codigos_ibge) and cached["investimento_saude_total"].notna().sum() > 550:
            print(f"  [cache] Reutilizando {SICONFI_CACHE_FILE.name} ({cached['investimento_saude_total'].notna().sum()}/645 cidades)")
            return cached

    t0 = time.time()
    import threading

    thread_local = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            thread_local.session = sess
        return sess

    rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(lambda code: _fetch_siconfi_city(code, _get_session()), c): c for c in codigos_ibge}
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            if done % 150 == 0 or done == len(codigos_ibge):
                ok_cnt = sum(1 for r in rows if pd.notna(r["investimento_saude_total"]))
                print(f"    -> {done}/{len(codigos_ibge)} municípios consultados ({ok_cnt} com dados | {time.time()-t0:.1f}s)")

    df_s = pd.DataFrame(rows).sort_values("codigo_ibge").reset_index(drop=True)
    SICONFI_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_s.to_csv(SICONFI_CACHE_FILE, index=False, encoding="utf-8")
    return df_s


def _parse_ripsa_indicator(url: str, filename: str, col_out: str, is_rate: bool = False) -> pd.DataFrame:
    """Extrai o indicador municipal anual mais recente (linha 'Total') de um CSV.zip da RIPSA."""
    p = _download_cached(url, filename)
    with zipfile.ZipFile(p) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, sep=",", encoding="utf-8", low_memory=False)

    sp = df[(df["sg_uf"] == "SP") & (df["sg_granularidade"] == "MN")].copy()
    if sp.empty:
        return pd.DataFrame(columns=["codigo_ibge_6", col_out])

    latest_anomes = int(sp["co_anomes"].max())
    sp_latest = sp[sp["co_anomes"] == latest_anomes].copy()

    sp_latest["co_ibge"] = pd.to_numeric(sp_latest["co_ibge"], errors="coerce")
    sp_latest["vl_indicador_calculado_mun"] = pd.to_numeric(
        sp_latest["vl_indicador_calculado_mun"], errors="coerce"
    ).fillna(0.0)

    if "ds_item_categoria" in sp_latest.columns:
        is_total = sp_latest["ds_item_categoria"].astype(str).str.strip().str.lower() == "total"
        if is_total.any():
            sp_latest = sp_latest[is_total]

    agg = sp_latest.groupby("co_ibge", as_index=False)["vl_indicador_calculado_mun"].mean() if is_rate else sp_latest.groupby("co_ibge", as_index=False)["vl_indicador_calculado_mun"].sum()
    agg = agg.rename(columns={"co_ibge": "codigo_ibge_6", "vl_indicador_calculado_mun": col_out})
    agg["codigo_ibge_6"] = agg["codigo_ibge_6"].astype(int)

    if is_rate:
        agg[col_out] = agg[col_out].round(2)
        print(
            f"    * RIPSA {col_out} ({latest_anomes}): mediana={agg[col_out].median():.2f}/100k | "
            f"máx={agg[col_out].max():.2f}/100k | cidades>0={(agg[col_out] > 0).sum()}"
        )
    else:
        agg[col_out] = agg[col_out].round(0).astype(int)
        print(f"    * RIPSA {col_out} ({latest_anomes}): {agg[col_out].sum():,} casos em SP ({(agg[col_out] > 0).sum()} municípios)")

    return agg


def fetch_epidemiological_data() -> tuple[pd.DataFrame, dict]:
    """Processa notificações de doenças imunopreveníveis em SP (SRAG, Dengue, Febre Amarela e 10 doenças RIPSA)."""
    print("\n[3/4] Processando notificações de doenças imunopreveníveis (SIVEP-Gripe, SINAN, MS e RIPSA)...")

    # 1. SRAG 2026 (Influenza, COVID-19, VSR e Óbitos)
    p_srag = _download_cached(SRAG_2026_URL, "srag_2026.parquet")
    srag = pd.read_parquet(
        p_srag,
        columns=["CO_MUN_RES", "SG_UF", "CLASSI_FIN", "EVOLUCAO", "PCR_VSR", "AN_VSR"],
    )
    srag_sp = srag[srag["SG_UF"].astype(str).str.upper() == "SP"].copy()
    srag_sp["codigo_ibge_6"] = pd.to_numeric(srag_sp["CO_MUN_RES"], errors="coerce")
    srag_sp = srag_sp.dropna(subset=["codigo_ibge_6"]).copy()
    srag_sp["codigo_ibge_6"] = srag_sp["codigo_ibge_6"].astype(int)

    classi = pd.to_numeric(srag_sp["CLASSI_FIN"], errors="coerce")
    evol = pd.to_numeric(srag_sp["EVOLUCAO"], errors="coerce")
    pcr_vsr = pd.to_numeric(srag_sp["PCR_VSR"], errors="coerce")
    an_vsr = pd.to_numeric(srag_sp["AN_VSR"], errors="coerce")

    srag_sp["is_influenza"] = (classi == 1).astype(int)
    srag_sp["is_covid"] = (classi == 5).astype(int)
    srag_sp["is_vsr"] = ((pcr_vsr == 1) | (an_vsr == 1)).astype(int)
    srag_sp["is_obito"] = (evol == 2).astype(int)

    srag_agg = srag_sp.groupby("codigo_ibge_6", as_index=False).agg(
        srag_total_2026=("CLASSI_FIN", "size"),
        srag_influenza_2026=("is_influenza", "sum"),
        srag_covid_2026=("is_covid", "sum"),
        srag_vsr_2026=("is_vsr", "sum"),
        srag_obitos_2026=("is_obito", "sum"),
    )
    print(
        f"    * SRAG 2026 (SP): {srag_agg['srag_total_2026'].sum():,} casos "
        f"(Influenza={srag_agg['srag_influenza_2026'].sum():,}, "
        f"COVID-19={srag_agg['srag_covid_2026'].sum():,}, "
        f"VSR={srag_agg['srag_vsr_2026'].sum():,}, "
        f"Óbitos={srag_agg['srag_obitos_2026'].sum():,})"
    )

    # 2. Dengue 2026 (SINAN Parquet)
    p_deng = _download_cached(DENGUE_2026_URL, "dengue_2026.parquet.zip")
    with zipfile.ZipFile(p_deng) as z:
        pq_name = [n for n in z.namelist() if n.endswith(".parquet")][0]
        with z.open(pq_name) as f:
            deng = pd.read_parquet(f, columns=["SG_UF", "ID_MN_RESI", "CLASSI_FIN", "EVOLUCAO"])

    deng_sp = deng[deng["SG_UF"].astype(str).str.strip().isin(["35", "SP"])].copy()
    deng_sp["codigo_ibge_6"] = pd.to_numeric(deng_sp["ID_MN_RESI"], errors="coerce")
    deng_sp = deng_sp.dropna(subset=["codigo_ibge_6"]).copy()
    deng_sp["codigo_ibge_6"] = deng_sp["codigo_ibge_6"].astype(int)

    deng_valid = deng_sp[deng_sp["CLASSI_FIN"].astype(str).str.strip() != "5"].copy()
    deng_valid["is_obito"] = (deng_valid["EVOLUCAO"].astype(str).str.strip() == "2").astype(int)

    deng_agg = deng_valid.groupby("codigo_ibge_6", as_index=False).agg(
        dengue_casos_2026=("CLASSI_FIN", "size"),
        dengue_obitos_2026=("is_obito", "sum"),
    )
    print(
        f"    * Dengue 2026 (SP): {deng_agg['dengue_casos_2026'].sum():,} casos prováveis/confirmados "
        f"({deng_agg['dengue_obitos_2026'].sum():,} óbitos)"
    )

    # 3. Febre Amarela 2024–2026
    p_fah = _download_cached(FA_HUMANOS_URL, "fa_humanos.csv")
    fah = pd.read_csv(p_fah, sep=";", encoding="latin1", low_memory=False)
    fah["ANO_IS"] = pd.to_numeric(fah["ANO_IS"], errors="coerce")
    fah_sp = fah[(fah["UF_LPI"].astype(str).str.upper() == "SP") & (fah["ANO_IS"] >= 2024)].copy()
    fah_sp["codigo_ibge_6"] = pd.to_numeric(fah_sp["COD_MUN_LPI"], errors="coerce")
    fah_agg = (
        fah_sp.dropna(subset=["codigo_ibge_6"])
        .groupby("codigo_ibge_6", as_index=False)
        .size()
        .rename(columns={"size": "febre_amarela_humanos_24_26"})
    )
    fah_agg["codigo_ibge_6"] = fah_agg["codigo_ibge_6"].astype(int)

    p_fae = _download_cached(FA_EPIZ_URL, "fa_epizootias.csv")
    fae = pd.read_csv(p_fae, sep=";", encoding="latin1", low_memory=False)
    col_ano_e = [c for c in fae.columns if "ANO" in c.upper()][0]
    col_uf_e = [c for c in fae.columns if "UF" in c.upper() and "COD" not in c.upper()][0]
    col_mun_e = [c for c in fae.columns if "COD_MUN" in c.upper()][0]
    fae[col_ano_e] = pd.to_numeric(fae[col_ano_e], errors="coerce")
    fae_sp = fae[(fae[col_uf_e].astype(str).str.upper() == "SP") & (fae[col_ano_e] >= 2024)].copy()
    fae_sp["codigo_ibge_6"] = pd.to_numeric(fae_sp[col_mun_e], errors="coerce")
    fae_agg = (
        fae_sp.dropna(subset=["codigo_ibge_6"])
        .groupby("codigo_ibge_6", as_index=False)
        .size()
        .rename(columns={"size": "febre_amarela_epizootias_24_26"})
    )
    fae_agg["codigo_ibge_6"] = fae_agg["codigo_ibge_6"].astype(int)
    print(
        f"    * Febre Amarela 2024–2026 (SP): {fah_agg['febre_amarela_humanos_24_26'].sum()} humanos | "
        f"{fae_agg['febre_amarela_epizootias_24_26'].sum()} epizootias"
    )

    # 4. Todas as doenças imunopreveníveis da RIPSA (Dimensão 1 casos + Dimensão 2 taxas)
    epi = srag_agg.merge(deng_agg, on="codigo_ibge_6", how="outer")
    epi = epi.merge(fah_agg, on="codigo_ibge_6", how="outer")
    epi = epi.merge(fae_agg, on="codigo_ibge_6", how="outer")

    ripsa_summary: dict[str, int | float] = {}
    for col_out, fname, url in RIPSA_COUNT_SOURCES:
        sub = _parse_ripsa_indicator(url, fname, col_out, is_rate=False)
        epi = epi.merge(sub, on="codigo_ibge_6", how="outer")
        ripsa_summary[col_out] = int(sub[col_out].sum()) if not sub.empty else 0

    for col_out, fname, url in RIPSA_RATE_SOURCES:
        sub = _parse_ripsa_indicator(url, fname, col_out, is_rate=True)
        epi = epi.merge(sub, on="codigo_ibge_6", how="outer")
        ripsa_summary[f"{col_out}_mediana"] = float(sub[col_out].median()) if not sub.empty else 0.0

    epi_meta = {
        "srag_2026_sp_total": int(srag_agg["srag_total_2026"].sum()),
        "srag_2026_sp_influenza": int(srag_agg["srag_influenza_2026"].sum()),
        "srag_2026_sp_covid": int(srag_agg["srag_covid_2026"].sum()),
        "srag_2026_sp_vsr": int(srag_agg["srag_vsr_2026"].sum()),
        "dengue_2026_sp_casos": int(deng_agg["dengue_casos_2026"].sum()),
        "febre_amarela_24_26_humanos": int(fah_agg["febre_amarela_humanos_24_26"].sum()),
        "febre_amarela_24_26_epizootias": int(fae_agg["febre_amarela_epizootias_24_26"].sum()),
        **ripsa_summary,
    }
    return epi, epi_meta


def build_pni_per_ubs(pni_period: str = "out_2026") -> dict:
    """Agrega doses por tipo de vacina para CADA posto/UBS (CNES) de SP e enriquece sp_ubs_cnes.csv."""
    print(f"\n[4/4] Agregando vacinas aplicadas por posto/UBS (PNI {pni_period} × CNES)...")
    pni_zip = DATA_RAW_DIR / f"vacinacao_{pni_period}_csv.zip"
    if not pni_zip.exists():
        print(f"  [aviso] Arquivo {pni_zip.name} não encontrado em data/raw/; pulando agregação por posto.")
        return {}

    t0 = time.time()
    # (codigo_ibge_6, codigo_cnes_7) -> Counter[vacina]
    vac_by_cnes: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    total_by_cnes: Counter[str] = Counter()

    with zipfile.ZipFile(pni_zip) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            reader = pd.read_csv(
                f,
                sep=";",
                encoding="latin1",
                usecols=[
                    "co_municipio_estabelecimento",
                    "co_cnes_estabelecimento",
                    "sg_imunobiologico",
                    "dt_deletado_rnds",
                ],
                dtype=str,
                chunksize=350_000,
                on_bad_lines="skip",
            )
            for chunk in reader:
                chunk = chunk[chunk["dt_deletado_rnds"].isna() | (chunk["dt_deletado_rnds"].str.strip() == "")]
                m_est = chunk["co_municipio_estabelecimento"].fillna("").str.strip()
                sp = chunk[m_est.str.startswith("35") & (m_est.str.len() >= 6)]
                if sp.empty:
                    continue

                sub = pd.DataFrame(
                    {
                        "m6": sp["co_municipio_estabelecimento"].str.slice(0, 6).values,
                        "cnes": sp["co_cnes_estabelecimento"].fillna("").str.strip().str.zfill(7).values,
                        "vac": sp["sg_imunobiologico"].fillna("Não especificada").str.strip().values,
                    }
                )
                for (m_str, cnes_str, vac_str), cnt in sub.value_counts().items():
                    if m_str.isdigit() and cnes_str.isdigit():
                        vac_by_cnes[(int(m_str), cnes_str)][vac_str] += int(cnt)
                        total_by_cnes[cnes_str] += int(cnt)

    # Salva tabela longa (codigo_ibge_6, codigo_cnes, vacina, doses)
    rows = []
    top_resumo_by_cnes: dict[str, str] = {}
    for (m6, cnes), counter in vac_by_cnes.items():
        top5 = counter.most_common(5)
        top_resumo_by_cnes[cnes] = ", ".join(f"{v} ({c:,})".replace(",", ".") for v, c in top5)
        for v, c in counter.most_common():
            rows.append({"codigo_ibge_6": m6, "codigo_cnes": cnes, "vacina": v, "doses": c})

    df_ubs_vac = (
        pd.DataFrame(rows).sort_values(["codigo_ibge_6", "codigo_cnes", "doses"], ascending=[True, True, False])
        if rows
        else pd.DataFrame(columns=["codigo_ibge_6", "codigo_cnes", "vacina", "doses"])
    )
    df_ubs_vac.to_csv(PNI_UBS_VACCINES_FILE, index=False, encoding="utf-8")

    # Enriquece sp_ubs_cnes.csv com total de doses e resumo das top vacinas daquele posto
    ubs_df = pd.read_csv(UBS_FILE, encoding="utf-8", dtype={"codigo_cnes": str, "cep": str})
    ubs_df["codigo_cnes"] = ubs_df["codigo_cnes"].str.strip().str.zfill(7)
    ubs_df["doses_aplicadas_mes"] = ubs_df["codigo_cnes"].map(lambda c: int(total_by_cnes.get(c, 0)))
    ubs_df["top_vacinas_resumo"] = ubs_df["codigo_cnes"].map(lambda c: top_resumo_by_cnes.get(c, "Sem registros no período"))
    ubs_df.to_csv(UBS_FILE, index=False, encoding="utf-8")

    n_ubs_active = int((ubs_df["doses_aplicadas_mes"] > 0).sum())
    doses_in_ubs = int(ubs_df["doses_aplicadas_mes"].sum())
    print(
        f"  [ok] Vacinas por posto salvas em {PNI_UBS_VACCINES_FILE.name} ({len(df_ubs_vac):,} linhas em {time.time()-t0:.1f}s) | "
        f"UBS SUS com vacinação ativa: {n_ubs_active:,}/{len(ubs_df):,} ({doses_in_ubs:,} doses nas UBS)"
    )
    return {
        "ubs_sus_vacinando": n_ubs_active,
        "doses_aplicadas_em_ubs_sus": doses_in_ubs,
        "linhas_ubs_vacinas": int(len(df_ubs_vac)),
    }


def enrich_municipios(force_siconfi: bool = False, pni_period: str = "out_2026") -> pd.DataFrame:
    """Enriquece sp_municipios_indicadores.csv e sp_ubs_cnes.csv com todos os novos indicadores."""
    if not MUNICIPIOS_FILE.exists():
        raise FileNotFoundError(f"{MUNICIPIOS_FILE} não encontrado. Execute scripts/etl/update_data.py primeiro.")

    df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")

    count_cols = [c for c, _, _ in RIPSA_COUNT_SOURCES]
    rate_cols = [c for c, _, _ in RIPSA_RATE_SOURCES]
    enrichment_cols = [
        "idhm_2010",
        "taxa_alfabetizacao_2022",
        "ano_siconfi",
        "despesa_total_mun",
        "investimento_saude_total",
        "investimento_atencao_basica",
        "investimento_vigilancia_epi",
        "investimento_educacao_total",
        "investimento_saude_per_capita",
        "investimento_atencao_basica_per_capita",
        "investimento_educacao_per_capita",
        "pct_orcamento_saude",
        "pct_orcamento_educacao",
        "srag_total_2026",
        "srag_influenza_2026",
        "srag_covid_2026",
        "srag_vsr_2026",
        "srag_obitos_2026",
        "srag_por_100k_hab",
        "dengue_casos_2026",
        "dengue_obitos_2026",
        "dengue_por_100k_hab",
        "febre_amarela_humanos_24_26",
        "febre_amarela_epizootias_24_26",
        *count_cols,
        *rate_cols,
    ]
    df = df.drop(columns=[c for c in enrichment_cols if c in df.columns])

    socio = fetch_socioeconomic(df)
    siconfi = fetch_siconfi_all(df["codigo_ibge"].astype(int).tolist(), force=force_siconfi)
    epi, epi_meta = fetch_epidemiological_data()
    ubs_pni_meta = build_pni_per_ubs(pni_period=pni_period)

    df = (
        df.merge(socio, on="codigo_ibge", how="left")
        .merge(siconfi, on="codigo_ibge", how="left")
        .merge(epi, on="codigo_ibge_6", how="left")
    )

    epi_int_cols = [
        "srag_total_2026",
        "srag_influenza_2026",
        "srag_covid_2026",
        "srag_vsr_2026",
        "srag_obitos_2026",
        "dengue_casos_2026",
        "dengue_obitos_2026",
        "febre_amarela_humanos_24_26",
        "febre_amarela_epizootias_24_26",
        *count_cols,
    ]
    for col in epi_int_cols:
        df[col] = df[col].fillna(0).astype(int)

    for col in rate_cols:
        df[col] = df[col].fillna(0.0).round(2)

    pop = df["populacao_estimada_2026"].astype(float)
    df["investimento_saude_per_capita"] = (df["investimento_saude_total"] / pop).round(2)
    df["investimento_atencao_basica_per_capita"] = (df["investimento_atencao_basica"] / pop).round(2)
    df["investimento_educacao_per_capita"] = (df["investimento_educacao_total"] / pop).round(2)
    df["pct_orcamento_saude"] = np.where(
        df["despesa_total_mun"] > 0,
        (df["investimento_saude_total"] / df["despesa_total_mun"] * 100.0).round(1),
        np.nan,
    )
    df["pct_orcamento_educacao"] = np.where(
        df["despesa_total_mun"] > 0,
        (df["investimento_educacao_total"] / df["despesa_total_mun"] * 100.0).round(1),
        np.nan,
    )
    df["srag_por_100k_hab"] = np.where(pop > 0, (df["srag_total_2026"] / pop * 100_000.0).round(1), 0.0)
    df["dengue_por_100k_hab"] = np.where(pop > 0, (df["dengue_casos_2026"] / pop * 100_000.0).round(1), 0.0)

    df.to_csv(MUNICIPIOS_FILE, index=False, encoding="utf-8")

    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    meta["enriched_at_utc"] = datetime.now(timezone.utc).isoformat()
    meta["siconfi_municipios_cobertos"] = int(df["investimento_saude_total"].notna().sum())
    meta["epidemiologia"] = epi_meta
    if ubs_pni_meta:
        meta["pni_por_ubs"] = ubs_pni_meta
    METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 76)
    print("ENRIQUECIMENTO COMPLETO CONCLUÍDO — SP (645 MUNICÍPIOS + VACINAS POR UBS)")
    print("=" * 76)
    print(f"Total colunas em sp_municipios_indicadores.csv: {len(df.columns)}")
    print(f"Tuberculose (BCG) — mediana SP:                 {df['tuberculose_taxa_100k_2024'].median():.2f} / 100k hab.")
    print(f"Hepatite B — cidades com casos em 2024:         {(df['hepatite_b_taxa_100k_2024'] > 0).sum()} municípios")
    print(f"Meningite não meningocócica (2025):             {df['meningite_nao_meningo_casos_2025'].sum():,} casos")
    print(f"Doença Meningocócica (2025):                    {df['meningococica_casos_2025'].sum():,} casos")
    print(f"Difteria / Rubéola / Tétano Neon. / Raiva:      {df['difteria_casos_2025'].sum()} / {df['rubeola_casos_2025'].sum()} / {df['tetano_neonatal_casos_2025'].sum()} / {df['raiva_humana_casos_2025'].sum()}")
    print("=" * 76)
    return df


if __name__ == "__main__":
    enrich_municipios()
