"""ETL da Pirâmide Etária Oficial (IBGE Censo 2022 — Tabela 9514) para os 645 municípios de SP.

Fonte oficial:
    IBGE API de Agregados v3 — Tabela 9514 (População residente, por sexo, idade e forma de declaração da idade)
    URL base: https://servicodados.ibge.gov.br/api/v3/agregados/9514/periodos/2022/variaveis/93

Gera / atualiza:
1. `data/processed/sp_ibge_piramide_etaria.parquet`:
   - 21 faixas etárias quinquenais (0–4 até 100+) × Homens e Mulheres para todos os 645 municípios de SP.
2. `data/processed/sp_municipios_indicadores.csv`:
   - População exata nas 5 faixas etárias do PNI (`pop_0_4_2022`, `pop_5_11_2022`, `pop_12_17_2022`,
     `pop_18_59_2022`, `pop_60_mais_2022`) e projeção proporcional 2026 (`pop_*_2026`);
   - Percentuais estruturais (`pct_pop_0_4`, `pct_pop_0_14`, `pct_pop_60_mais`, `indice_envelhecimento`);
   - Taxas vacinais por público-alvo (cruzando última competência disponível em `pni_historico/municipios`
     com o denominador etário real 2026):
       * `doses_0_4_por_1000_criancas`
       * `doses_5_11_por_1000`
       * `doses_12_17_por_1000`
       * `doses_18_59_por_1000`
       * `doses_60_mais_por_1000_idosos`
3. `data/processed/metadata.json`: bloco `ibge_piramide_etaria` + fonte oficial.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import IBGE_PYRAMID_FILE, METADATA_FILE, MUNICIPIOS_FILE, PNI_HIST_DIR

IBGE_9514_BASE_URL = "https://servicodados.ibge.gov.br/api/v3/agregados/9514/periodos/2022/variaveis/93"

# 21 faixas quinquenais oficiais da Tabela 9514 (Classificação 287 — Idade, nível 1)
PYRAMID_AGE_GROUPS: list[tuple[str, str]] = [
    ("93070", "0 a 4 anos"),
    ("93084", "5 a 9 anos"),
    ("93085", "10 a 14 anos"),
    ("93086", "15 a 19 anos"),
    ("93087", "20 a 24 anos"),
    ("93088", "25 a 29 anos"),
    ("93089", "30 a 34 anos"),
    ("93090", "35 a 39 anos"),
    ("93091", "40 a 44 anos"),
    ("93092", "45 a 49 anos"),
    ("93093", "50 a 54 anos"),
    ("93094", "55 a 59 anos"),
    ("93095", "60 a 64 anos"),
    ("93096", "65 a 69 anos"),
    ("93097", "70 a 74 anos"),
    ("93098", "75 a 79 anos"),
    ("49108", "80 a 84 anos"),
    ("49109", "85 a 89 anos"),
    ("60040", "90 a 94 anos"),
    ("60041", "95 a 99 anos"),
    ("6653", "100 anos ou mais"),
]

# Idades simples 10 a 19 anos (Classificação 287, nível 2) para montar faixas exatas do PNI (5–11, 12–17, 18–59)
SINGLE_AGES_10_19: dict[str, int] = {
    "6567": 10,
    "6568": 11,
    "6569": 12,
    "6570": 13,
    "6571": 14,
    "6572": 15,
    "6573": 16,
    "6574": 17,
    "6575": 18,
    "6576": 19,
}

AGE_COLS_OUTPUT = [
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
]


def _fetch_ibge_json(classificacao: str) -> list[dict]:
    url = f"{IBGE_9514_BASE_URL}?localidades=N6[N3[35]]&classificacao={classificacao}"
    r = requests.get(url, timeout=120, headers={"User-Agent": "VacinaSP-AI/1.0"})
    r.raise_for_status()
    return r.json()


def _parse_int(val: object) -> int:
    if val in (None, "", "-", "...", "X"):
        return 0
    return int(round(float(str(val).replace(",", "."))))


def fetch_pyramid_by_sex() -> pd.DataFrame:
    """Coleta os 21 grupos quinquenais × Homens e Mulheres para os 645 municípios de SP."""
    age_ids = ",".join(cat_id for cat_id, _ in PYRAMID_AGE_GROUPS)
    age_order = {cat_id: idx for idx, (cat_id, _) in enumerate(PYRAMID_AGE_GROUPS)}
    age_label = {cat_id: label for cat_id, label in PYRAMID_AGE_GROUPS}

    rows: list[dict] = []
    for sex_id, sex_name in (("4", "Homens"), ("5", "Mulheres")):
        print(f"  [IBGE 9514] Baixando pirâmide quinquenal — {sex_name} (645 municípios)...")
        data = _fetch_ibge_json(f"2[{sex_id}]|287[{age_ids}]|286[113635]")
        for res in data[0]["resultados"]:
            # Identifica a categoria de idade (classificação 287)
            age_cat_id = None
            for cl in res.get("classificacoes", []):
                if str(cl.get("id")) == "287":
                    age_cat_id = next(iter(cl["categoria"].keys()))
                    break
            if age_cat_id not in age_order:
                continue
            for item in res.get("series", []):
                cod7 = int(item["localidade"]["id"])
                pop = _parse_int(item["serie"].get("2022"))
                rows.append(
                    {
                        "codigo_ibge": cod7,
                        "ordem_faixa": age_order[age_cat_id],
                        "faixa_id": age_cat_id,
                        "faixa_etaria": age_label[age_cat_id],
                        "sexo": sex_name,
                        "populacao_2022": pop,
                    }
                )

    df = pd.DataFrame(rows)
    piv = (
        df.pivot_table(
            index=["codigo_ibge", "ordem_faixa", "faixa_id", "faixa_etaria"],
            columns="sexo",
            values="populacao_2022",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
        .rename(columns={"Homens": "homens", "Mulheres": "mulheres"})
    )
    piv["homens"] = piv["homens"].astype(int)
    piv["mulheres"] = piv["mulheres"].astype(int)
    piv["total"] = (piv["homens"] + piv["mulheres"]).astype(int)
    return piv.sort_values(["codigo_ibge", "ordem_faixa"]).reset_index(drop=True)


def fetch_single_ages_10_19() -> pd.DataFrame:
    """Coleta idades simples 10–19 anos (Total) para decomposição exata das faixas PNI (5–11, 12–17, 18–59)."""
    print("  [IBGE 9514] Baixando idades simples 10–19 anos para recorte exato do PNI...")
    age_ids = ",".join(SINGLE_AGES_10_19.keys())
    data = _fetch_ibge_json(f"2[6794]|287[{age_ids}]|286[113635]")

    records: dict[int, dict[int, int]] = {}
    for res in data[0]["resultados"]:
        age_cat_id = None
        for cl in res.get("classificacoes", []):
            if str(cl.get("id")) == "287":
                age_cat_id = next(iter(cl["categoria"].keys()))
                break
        if age_cat_id not in SINGLE_AGES_10_19:
            continue
        age_num = SINGLE_AGES_10_19[age_cat_id]
        for item in res.get("series", []):
            cod7 = int(item["localidade"]["id"])
            records.setdefault(cod7, {})[age_num] = _parse_int(item["serie"].get("2022"))

    rows = []
    for cod7, age_map in sorted(records.items()):
        rows.append(
            {
                "codigo_ibge": cod7,
                "pop_10_11": age_map.get(10, 0) + age_map.get(11, 0),
                "pop_12_17": sum(age_map.get(a, 0) for a in range(12, 18)),
                "pop_18_19": age_map.get(18, 0) + age_map.get(19, 0),
            }
        )
    return pd.DataFrame(rows)


def _load_latest_pni_hist_mun() -> tuple[pd.DataFrame, str]:
    """Carrega a partição ano/mês mais recente de pni_historico/municipios para taxas etárias."""
    mun_dir = PNI_HIST_DIR / "municipios"
    if not mun_dir.exists():
        return pd.DataFrame(), ""
    files = sorted(mun_dir.rglob("*.parquet"))
    if not files:
        return pd.DataFrame(), ""
    latest_file = files[-1]
    df = pd.read_parquet(latest_file)
    if df.empty:
        return df, ""
    ano = int(df["ano"].iloc[0])
    mes = int(df["mes"].iloc[0])
    return df, f"{ano}-{mes:02d}"


def build_pni_age_summary(pyramid_df: pd.DataFrame, single_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega as faixas quinquenais + idades simples 10–19 nas 5 faixas exatas do PNI."""
    wide = pyramid_df.pivot(index="codigo_ibge", columns="faixa_id", values="total").fillna(0).astype(int)
    s = single_df.set_index("codigo_ibge")
    wide = wide.join(s, how="left").fillna(0).astype(int)

    elderly_ids = ["93095", "93096", "93097", "93098", "49108", "49109", "60040", "60041", "6653"]
    adult_20_59_ids = ["93087", "93088", "93089", "93090", "93091", "93092", "93093", "93094"]

    out = pd.DataFrame(index=wide.index)
    out["pop_0_4_2022"] = wide["93070"]
    out["pop_5_11_2022"] = wide["93084"] + wide["pop_10_11"]
    out["pop_12_17_2022"] = wide["pop_12_17"]
    out["pop_18_59_2022"] = wide["pop_18_19"] + wide[adult_20_59_ids].sum(axis=1)
    out["pop_60_mais_2022"] = wide[elderly_ids].sum(axis=1)
    out["pop_0_14_2022"] = wide["93070"] + wide["93084"] + wide["93085"]

    pop_tot = (
        out["pop_0_4_2022"]
        + out["pop_5_11_2022"]
        + out["pop_12_17_2022"]
        + out["pop_18_59_2022"]
        + out["pop_60_mais_2022"]
    ).clip(lower=1)

    out["pct_pop_0_4"] = (out["pop_0_4_2022"] / pop_tot * 100.0).round(2)
    out["pct_pop_0_14"] = (out["pop_0_14_2022"] / pop_tot * 100.0).round(2)
    out["pct_pop_60_mais"] = (out["pop_60_mais_2022"] / pop_tot * 100.0).round(2)
    out["indice_envelhecimento"] = (out["pop_60_mais_2022"] / out["pop_0_14_2022"].clip(lower=1) * 100.0).round(1)

    return out.reset_index()


def main() -> None:
    t0 = time.time()
    print("=== ENRIQUECIMENTO IBGE CENSO 2022 — PIRÂMIDE ETÁRIA & TAXAS POR PÚBLICO-ALVO (SP) ===")
    if not MUNICIPIOS_FILE.exists():
        raise FileNotFoundError(f"Arquivo base não encontrado: {MUNICIPIOS_FILE}")

    pyramid_df = fetch_pyramid_by_sex()
    single_df = fetch_single_ages_10_19()

    # Salva pirâmide etária completa (21 faixas × Homens/Mulheres × 645 cidades) em Parquet compacto
    IBGE_PYRAMID_FILE.parent.mkdir(parents=True, exist_ok=True)
    pyramid_df.drop(columns=["faixa_id"]).to_parquet(IBGE_PYRAMID_FILE, index=False)
    print(
        f"  [ok] Pirâmide etária salva em {IBGE_PYRAMID_FILE.name} "
        f"({len(pyramid_df):,} linhas | {pyramid_df['codigo_ibge'].nunique()} municípios | "
        f"{IBGE_PYRAMID_FILE.stat().st_size / 1e3:.1f} KB)"
    )

    age_summary = build_pni_age_summary(pyramid_df, single_df)

    # Mescla no CSV municipal (idempotente)
    mun_df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
    mun_df = mun_df.drop(columns=[c for c in AGE_COLS_OUTPUT if c in mun_df.columns])
    mun_df = mun_df.merge(age_summary, on="codigo_ibge", how="left")

    # Projeta cada faixa proporcionalmente para a população estimada 2026
    pop_c22 = pd.to_numeric(mun_df["populacao_censo_2022"], errors="coerce").clip(lower=1)
    pop_e26 = pd.to_numeric(mun_df["populacao_estimada_2026"], errors="coerce").clip(lower=1)
    scale_26 = pop_e26 / pop_c22

    for band in ("0_4", "5_11", "12_17", "18_59", "60_mais"):
        mun_df[f"pop_{band}_2022"] = mun_df[f"pop_{band}_2022"].fillna(0).astype(int)
        mun_df[f"pop_{band}_2026"] = np.round(mun_df[f"pop_{band}_2022"] * scale_26).astype(int)
    mun_df["pop_0_14_2022"] = mun_df["pop_0_14_2022"].fillna(0).astype(int)

    # Calcula taxas vacinais por público-alvo usando a última competência do histórico PNI (out/2026)
    pni_latest, pni_ref = _load_latest_pni_hist_mun()
    if not pni_latest.empty:
        pni_cols = ["codigo_ibge_6", "doses_0_4", "doses_5_11", "doses_12_17", "doses_18_59", "doses_60_mais"]
        pni_sub = pni_latest[[c for c in pni_cols if c in pni_latest.columns]].copy()
        tmp = mun_df[["codigo_ibge_6"]].merge(pni_sub, on="codigo_ibge_6", how="left").fillna(0)

        rate_specs = [
            ("doses_0_4", "pop_0_4_2026", "doses_0_4_por_1000_criancas"),
            ("doses_5_11", "pop_5_11_2026", "doses_5_11_por_1000"),
            ("doses_12_17", "pop_12_17_2026", "doses_12_17_por_1000"),
            ("doses_18_59", "pop_18_59_2026", "doses_18_59_por_1000"),
            ("doses_60_mais", "pop_60_mais_2026", "doses_60_mais_por_1000_idosos"),
        ]
        for dose_col, pop_col, out_col in rate_specs:
            if dose_col in tmp.columns:
                denom = mun_df[pop_col].clip(lower=1).astype(float)
                mun_df[out_col] = (tmp[dose_col].astype(float) / denom * 1000.0).round(2)
            else:
                mun_df[out_col] = np.nan
    else:
        for out_col in (
            "doses_0_4_por_1000_criancas",
            "doses_5_11_por_1000",
            "doses_12_17_por_1000",
            "doses_18_59_por_1000",
            "doses_60_mais_por_1000_idosos",
        ):
            mun_df[out_col] = np.nan

    mun_df.to_csv(MUNICIPIOS_FILE, index=False, encoding="utf-8")
    print(f"  [ok] Atualizado {MUNICIPIOS_FILE.name} ({len(mun_df)} municípios, {len(mun_df.columns)} colunas)")

    # Atualiza metadata.json
    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    meta.setdefault("sources", {})["ibge_piramide_etaria_2022"] = (
        "https://servicodados.ibge.gov.br/api/v3/agregados/9514"
    )
    pop_sp_22 = int(mun_df["populacao_censo_2022"].sum())
    pop_0_4_sp = int(mun_df["pop_0_4_2022"].sum())
    pop_60_sp = int(mun_df["pop_60_mais_2022"].sum())
    pop_0_14_sp = int(mun_df["pop_0_14_2022"].sum())
    meta["ibge_piramide_etaria"] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tabela_ibge": "9514",
        "municipios_cobertos": int(pyramid_df["codigo_ibge"].nunique()),
        "faixas_quinquenais": len(PYRAMID_AGE_GROUPS),
        "pni_referencia_taxas_etarias": pni_ref,
        "sp_pop_0_4_2022": pop_0_4_sp,
        "sp_pct_0_4": round(pop_0_4_sp / max(pop_sp_22, 1) * 100.0, 2),
        "sp_pop_60_mais_2022": pop_60_sp,
        "sp_pct_60_mais": round(pop_60_sp / max(pop_sp_22, 1) * 100.0, 2),
        "sp_indice_envelhecimento": round(pop_60_sp / max(pop_0_14_sp, 1) * 100.0, 1),
        "mediana_doses_0_4_por_1000": round(float(mun_df["doses_0_4_por_1000_criancas"].median()), 2),
        "mediana_doses_60_mais_por_1000": round(float(mun_df["doses_60_mais_por_1000_idosos"].median()), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n--- RESUMO PIRÂMIDE ETÁRIA (SP — IBGE CENSO 2022) ---")
    print(f"Crianças 0–4 anos (2022):      {pop_0_4_sp:,} ({meta['ibge_piramide_etaria']['sp_pct_0_4']:.2f}%)")
    print(f"Idosos 60+ anos (2022):        {pop_60_sp:,} ({meta['ibge_piramide_etaria']['sp_pct_60_mais']:.2f}%)")
    print(f"Índice de Envelhecimento (SP): {meta['ibge_piramide_etaria']['sp_indice_envelhecimento']:.1f} idosos / 100 jovens 0–14")
    print(f"Mediana SP (0–4 anos, {pni_ref}):  {meta['ibge_piramide_etaria']['mediana_doses_0_4_por_1000']:.1f} doses / 1.000 crianças")
    print(f"Mediana SP (60+ anos, {pni_ref}):  {meta['ibge_piramide_etaria']['mediana_doses_60_mais_por_1000']:.1f} doses / 1.000 idosos")
    print(f"Concluído em {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
