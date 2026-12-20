"""ETL Histórico Particionado do PNI (2020–2026) — Estado de São Paulo.

Processa os microdados oficiais do PNI (OpenDataSUS S3) em streaming, 1 mês por vez,
gerando 4 tabelas analíticas em Parquet particionadas por `ano` e `mes` (Hive-style:
`data/processed/pni_historico/<tabela>/ano=YYYY/mes=MM/data.parquet`) e removendo
automaticamente cada `.zip` bruto logo após a agregação para economizar disco.

Dimensões preservadas (11 dimensões estratégicas):
- Posto/UBS (`codigo_cnes`), Município local (`codigo_ibge_6`) e Município de residência
- Tipo de vacina (`vacina` via `sg_imunobiologico`)
- Natureza (`SUS` vs. `Privado`) e Tipo de estabelecimento (`UBS`, `Hospital`, `Clínica`...)
- Estratégia (`Rotina`, `Campanha`, `Especial`)
- Faixa etária (`0-4`, `5-11`, `12-17`, `18-59`, `60+`)
- Dia útil vs. Fim de semana (`sábado/domingo` via `dt_vacina`)
- Tipo de dose (`1ª Dose`, `2ª/3ª Dose`, `Reforço`, `Única`)
- Condição maternal (`Gestante / Puérpera`)
- Atraso de envio à RNDS (`dt_entrada_rnds - dt_vacina` em dias)

Uso:
    # Padrão: trimestral (Jan, Abr, Jul, Out) de 2020 a 2026 (28 meses) com retomada automática
    python scripts/etl/build_pni_history.py

    # Rodar apenas um recorte ou todos os meses posteriormente (pula partições já prontas)
    python scripts/etl/build_pni_history.py --years 2020-2026 --months 1,4,7,10
    python scripts/etl/build_pni_history.py --preset all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

PNI_HIST_DIR = DATA_PROCESSED_DIR / "pni_historico"
PNI_ZIP_URL = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/PNI/csv/vacinacao_{slug}_{year}_csv.zip"

MONTH_NUM_TO_SLUG = {
    1: "jan",
    2: "fev",
    3: "mar",
    4: "abr",
    5: "mai",
    6: "jun",
    7: "jul",
    8: "ago",
    9: "set",
    10: "out",
    11: "nov",
    12: "dez",
}

TABLES = ("municipios", "ubs", "vacinas_mun", "vacinas_ubs")


def _partition_paths(year: int, month: int) -> dict[str, Path]:
    return {
        tbl: PNI_HIST_DIR / tbl / f"ano={year}" / f"mes={month:02d}" / "data.parquet"
        for tbl in TABLES
    }


def _is_partition_done(year: int, month: int) -> bool:
    paths = _partition_paths(year, month)
    return all(p.exists() and p.stat().st_size > 0 for p in paths.values())


def _detect_col(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _download_zip(url: str, dest: Path) -> bool:
    """Baixa o ZIP com streaming e retries. Retorna False se o arquivo não existir (403/404)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    [cache] Reutilizando {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True

    tmp = dest.with_suffix(".zip.part")
    for attempt in range(1, 4):
        try:
            t0 = time.time()
            with requests.get(url, stream=True, timeout=600, headers={"User-Agent": "Mozilla/5.0"}) as r:
                if r.status_code in (403, 404):
                    print(f"    [aviso] Arquivo indisponível no S3 (HTTP {r.status_code}): {url}")
                    return False
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                downloaded = 0
                last_mark = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(downloaded * 100 / total)
                            if pct >= last_mark + 25:
                                speed = downloaded / 1e6 / max(time.time() - t0, 0.1)
                                print(f"      download {pct}% ({downloaded/1e6:.0f}/{total/1e6:.0f} MB | {speed:.1f} MB/s)")
                                last_mark = pct
            tmp.replace(dest)
            print(f"    [ok] Baixado {dest.name} ({dest.stat().st_size/1e6:.0f} MB em {time.time()-t0:.1f}s)")
            return True
        except Exception as exc:
            print(f"    [retry {attempt}/3] Falha no download ({exc})")
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(3 * attempt)

    raise RuntimeError(f"Falha ao baixar {url} após 3 tentativas.")


def _write_parquet_atomic(df: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="snappy")
    tmp.replace(dest)


def process_month(year: int, month: int, keep_zips: bool = False) -> dict | None:
    """Baixa, agrega em streaming (SP) e salva as 4 partições Parquet de um (ano, mes)."""
    slug = MONTH_NUM_TO_SLUG[month]
    url = PNI_ZIP_URL.format(slug=slug, year=year)
    zip_path = DATA_RAW_DIR / f"vacinacao_{slug}_{year}_csv.zip"
    preexisted = zip_path.exists() and zip_path.stat().st_size > 0

    if not _download_zip(url, zip_path):
        return None

    t0 = time.time()
    try:
        with zipfile.ZipFile(zip_path) as z:
            csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise RuntimeError(f"Sem CSV dentro de {zip_path.name}")
            csv_name = csv_names[0]

            with z.open(csv_name) as fh:
                first_line = fh.readline().decode("latin1", errors="ignore").strip()
            sep = ";" if first_line.count(";") >= first_line.count(",") else ","
            header_cols = [c.strip().strip('"') for c in first_line.split(sep)]

            c_mun_est = _detect_col(header_cols, ["co_municipio_estabelecimento", "codigo_municipio_estabelecimento"])
            c_mun_pac = _detect_col(header_cols, ["co_municipio_paciente", "codigo_municipio_paciente"])
            c_cnes = _detect_col(header_cols, ["co_cnes_estabelecimento", "codigo_cnes_estabelecimento"])
            c_vac = _detect_col(header_cols, ["sg_imunobiologico", "ds_nome", "ds_vacina", "co_vacina"])
            c_estrat = _detect_col(header_cols, ["no_estrategia", "ds_estrategia_vacinacao", "co_estrategia_vacinacao"])
            c_nat = _detect_col(header_cols, ["ds_natureza_estabelecimento", "co_natureza_estabelecimento"])
            c_tipo_est = _detect_col(header_cols, ["ds_tipo_estabelecimento", "co_tipo_estabelecimento"])
            c_idade = _detect_col(header_cols, ["nu_idade_paciente", "numero_idade_paciente"])
            c_dt_vac = _detect_col(header_cols, ["dt_vacina", "data_vacina"])
            c_dt_rnds = _detect_col(header_cols, ["dt_entrada_rnds", "data_entrada_rnds"])
            c_dose = _detect_col(header_cols, ["ds_tipo_dose", "co_dose_vacina"])
            c_mat = _detect_col(header_cols, ["ds_condicao_maternal", "co_condicao_maternal"])
            c_del = _detect_col(header_cols, ["dt_deletado_rnds", "data_deletado_rnds"])

            usecols = [
                c
                for c in [
                    c_mun_est,
                    c_mun_pac,
                    c_cnes,
                    c_vac,
                    c_estrat,
                    c_nat,
                    c_tipo_est,
                    c_idade,
                    c_dt_vac,
                    c_dt_rnds,
                    c_dose,
                    c_mat,
                    c_del,
                ]
                if c
            ]

            # Acumuladores em memória (leves — apenas agregados de SP)
            mun_stats: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            mun_cnes: dict[int, set[str]] = defaultdict(set)
            doses_resid: Counter[int] = Counter()

            ubs_stats: dict[tuple[int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
            ubs_meta: dict[tuple[int, str], tuple[str, str]] = {}

            vac_mun: Counter[tuple[int, str]] = Counter()
            vac_ubs: Counter[tuple[int, str, str]] = Counter()

            total_br = 0
            total_sp = 0

            with z.open(csv_name) as f:
                reader = pd.read_csv(
                    f,
                    sep=sep,
                    encoding="latin1",
                    usecols=usecols,
                    dtype=str,
                    chunksize=350_000,
                    on_bad_lines="skip",
                )
                for chunk in reader:
                    total_br += len(chunk)
                    if c_del and c_del in chunk.columns:
                        chunk = chunk[chunk[c_del].isna() | (chunk[c_del].str.strip() == "")]

                    # Residentes SP (independente de onde vacinaram)
                    if c_mun_pac:
                        mp = chunk[c_mun_pac].fillna("").str.strip()
                        mask_p = mp.str.startswith("35") & (mp.str.len() >= 6)
                        if mask_p.any():
                            for m_str, cnt in mp[mask_p].str.slice(0, 6).value_counts().items():
                                if m_str.isdigit():
                                    doses_resid[int(m_str)] += int(cnt)

                    # Estabelecimentos SP
                    if not c_mun_est:
                        continue
                    me = chunk[c_mun_est].fillna("").str.strip()
                    mask_e = me.str.startswith("35") & (me.str.len() >= 6)
                    sp = chunk.loc[mask_e].copy()
                    if sp.empty:
                        continue

                    total_sp += len(sp)
                    sp["_m6"] = sp[c_mun_est].str.strip().str.slice(0, 6)
                    sp = sp[sp["_m6"].str.isdigit()].copy()
                    if sp.empty:
                        continue
                    sp["_m6_int"] = sp["_m6"].astype(int)
                    sp["_cnes"] = (
                        sp[c_cnes].fillna("").str.strip().str.zfill(7) if c_cnes else "0000000"
                    )
                    sp["_vac"] = (
                        sp[c_vac].fillna("Não especificada").str.strip() if c_vac else "Não especificada"
                    )

                    # Natureza SUS vs Privado (evita classificar registros vazios/NaN como Privado)
                    if c_nat:
                        nat_u = sp[c_nat].fillna("").str.upper().str.strip()
                        is_sus_mask = (
                            nat_u.str.contains("PUBLICA|PÚBLICA|SEM FINS", regex=True, na=False)
                            | (nat_u == "1")
                        )
                        is_priv_mask = (
                            nat_u.str.contains("PRIVAD|EMPRESAR|LUCRATIV", regex=True, na=False)
                            & ~nat_u.str.contains("SEM FINS", regex=False, na=False)
                        ) | (nat_u == "2")
                        sp["_is_sus"] = is_sus_mask.astype(int)
                        sp["_is_priv"] = is_priv_mask.astype(int)
                        sp["_nat_label"] = np.where(
                            is_sus_mask,
                            "SUS",
                            np.where(is_priv_mask, "Privado", "Não informado"),
                        )
                    else:
                        sp["_is_sus"] = 1
                        sp["_is_priv"] = 0
                        sp["_nat_label"] = "SUS"

                    sp["_tipo_est"] = (
                        sp[c_tipo_est].fillna("Não informado").str.strip() if c_tipo_est else "Não informado"
                    )

                    # Estratégia
                    if c_estrat:
                        eu = sp[c_estrat].fillna("").str.upper().str.strip()
                        sp["_is_rotina"] = (eu.str.contains("ROTINA", na=False) | (eu == "1")).astype(int)
                        sp["_is_camp"] = eu.str.contains("CAMPANHA|INTENSIF|MULTIVACIN", na=False).astype(int)
                        sp["_is_esp"] = eu.str.contains("ESPECIAL|BLOQUEIO|SOROTERAP", na=False).astype(int)
                    else:
                        sp["_is_rotina"] = 0
                        sp["_is_camp"] = 0
                        sp["_is_esp"] = 0

                    # Dia útil vs Fim de semana + atraso RNDS
                    if c_dt_vac:
                        dt_v = pd.to_datetime(sp[c_dt_vac].str.slice(0, 10), errors="coerce")
                        sp["_is_fds"] = (dt_v.dt.day_of_week >= 5).fillna(False).astype(int)
                        sp["_is_util"] = (dt_v.dt.day_of_week < 5).fillna(False).astype(int)
                        if c_dt_rnds:
                            dt_r = pd.to_datetime(sp[c_dt_rnds].str.slice(0, 10), errors="coerce")
                            delay = (dt_r - dt_v).dt.days
                            valid_delay = delay.where((delay >= 0) & (delay <= 365))
                            sp["_delay_sum"] = valid_delay.fillna(0.0)
                            sp["_delay_cnt"] = valid_delay.notna().astype(int)
                        else:
                            sp["_delay_sum"] = 0.0
                            sp["_delay_cnt"] = 0
                    else:
                        sp["_is_fds"] = 0
                        sp["_is_util"] = 0
                        sp["_delay_sum"] = 0.0
                        sp["_delay_cnt"] = 0

                    # Faixas etárias
                    if c_idade:
                        age = pd.to_numeric(sp[c_idade], errors="coerce")
                        sp["_a_0_4"] = ((age >= 0) & (age <= 4)).astype(int)
                        sp["_a_5_11"] = ((age >= 5) & (age <= 11)).astype(int)
                        sp["_a_12_17"] = ((age >= 12) & (age <= 17)).astype(int)
                        sp["_a_18_59"] = ((age >= 18) & (age <= 59)).astype(int)
                        sp["_a_60"] = (age >= 60).astype(int)
                    else:
                        for c_age in ("_a_0_4", "_a_5_11", "_a_12_17", "_a_18_59", "_a_60"):
                            sp[c_age] = 0

                    # Gestante / Puérpera (inclui grafia com acento PUÉRPERA)
                    if c_mat:
                        mu = sp[c_mat].fillna("").str.upper().str.strip()
                        sp["_is_gest"] = (
                            mu.str.contains(r"GESTANTE|PU[EÉ]RP", regex=True, na=False) | mu.isin(["2", "3"])
                        ).astype(int)
                    else:
                        sp["_is_gest"] = 0

                    # Tipo de dose
                    if c_dose:
                        du = sp[c_dose].fillna("").str.upper().str.strip()
                        sp["_d1"] = du.str.contains(r"1[ªA]?\s*DOSE|^D1$", regex=True, na=False).astype(int)
                        sp["_d2_d3"] = du.str.contains(r"[23][ªA]?\s*DOSE|^D[23]$", regex=True, na=False).astype(int)
                        sp["_d_ref"] = du.str.contains("REFOR|ADICIONAL|REVAX", na=False).astype(int)
                        sp["_d_unica"] = du.str.contains("UNICA|ÚNICA|^DU$", na=False).astype(int)
                    else:
                        sp["_d1"] = sp["_d2_d3"] = sp["_d_ref"] = sp["_d_unica"] = 0

                    sp["_one"] = 1

                    # 1) Agrega por Município
                    mun_cols = [
                        "_one", "_is_sus", "_is_priv", "_is_rotina", "_is_camp", "_is_esp",
                        "_is_util", "_is_fds", "_a_0_4", "_a_5_11", "_a_12_17", "_a_18_59", "_a_60",
                        "_is_gest", "_d1", "_d2_d3", "_d_ref", "_d_unica", "_delay_sum", "_delay_cnt",
                    ]
                    g_mun = sp.groupby("_m6_int")[mun_cols].sum()
                    for m6, r in g_mun.iterrows():
                        d = mun_stats[int(m6)]
                        for col in mun_cols:
                            d[col] += float(r[col])

                    for m6, cnes_val in sp[["_m6_int", "_cnes"]].drop_duplicates().itertuples(index=False):
                        mun_cnes[int(m6)].add(str(cnes_val))

                    # 2) Agrega por Posto/UBS (CNES)
                    ubs_cols = [
                        "_one", "_is_rotina", "_is_camp", "_is_fds",
                        "_a_0_4", "_a_5_11", "_a_12_17", "_a_18_59", "_a_60", "_is_gest",
                    ]
                    g_ubs = sp.groupby(["_m6_int", "_cnes"])[ubs_cols].sum()
                    for (m6, cnes_val), r in g_ubs.iterrows():
                        key = (int(m6), str(cnes_val))
                        d = ubs_stats[key]
                        for col in ubs_cols:
                            d[col] += float(r[col])

                    # Captura natureza e tipo do estabelecimento (1º registro observado)
                    for m6, cnes_val, nat_l, tipo_l in (
                        sp[["_m6_int", "_cnes", "_nat_label", "_tipo_est"]]
                        .drop_duplicates(subset=["_m6_int", "_cnes"])
                        .itertuples(index=False)
                    ):
                        key = (int(m6), str(cnes_val))
                        if key not in ubs_meta:
                            ubs_meta[key] = (str(nat_l), str(tipo_l))

                    # 3) Vacina × Município
                    for (m6, v_nm), cnt in sp.groupby(["_m6_int", "_vac"]).size().items():
                        vac_mun[(int(m6), str(v_nm))] += int(cnt)

                    # 4) Vacina × Posto (CNES)
                    for (m6, cnes_val, v_nm), cnt in sp.groupby(["_m6_int", "_cnes", "_vac"]).size().items():
                        vac_ubs[(int(m6), str(cnes_val), str(v_nm))] += int(cnt)

        # Constrói os 4 DataFrames particionados com colunas `ano` e `mes`
        all_m6 = sorted(set(mun_stats.keys()) | set(doses_resid.keys()))
        mun_rows = []
        for m6 in all_m6:
            d = mun_stats.get(m6, {})
            doses_tot = int(d.get("_one", 0))
            doses_res = int(doses_resid.get(m6, 0))
            d_cnt = d.get("_delay_cnt", 0)
            avg_delay = round(d.get("_delay_sum", 0.0) / d_cnt, 2) if d_cnt > 0 else np.nan
            mun_rows.append(
                {
                    "ano": year,
                    "mes": month,
                    "codigo_ibge_6": m6,
                    "doses_total": doses_tot,
                    "doses_residentes": doses_res,
                    "saldo_fluxo": doses_tot - doses_res,
                    "doses_sus": int(d.get("_is_sus", 0)),
                    "doses_privado": int(d.get("_is_priv", 0)),
                    "doses_rotina": int(d.get("_is_rotina", 0)),
                    "doses_campanha": int(d.get("_is_camp", 0)),
                    "doses_especial": int(d.get("_is_esp", 0)),
                    "doses_dia_util": int(d.get("_is_util", 0)),
                    "doses_fim_de_semana": int(d.get("_is_fds", 0)),
                    "doses_0_4": int(d.get("_a_0_4", 0)),
                    "doses_5_11": int(d.get("_a_5_11", 0)),
                    "doses_12_17": int(d.get("_a_12_17", 0)),
                    "doses_18_59": int(d.get("_a_18_59", 0)),
                    "doses_60_mais": int(d.get("_a_60", 0)),
                    "doses_gestante_puerpera": int(d.get("_is_gest", 0)),
                    "doses_d1": int(d.get("_d1", 0)),
                    "doses_d2_d3": int(d.get("_d2_d3", 0)),
                    "doses_reforco": int(d.get("_d_ref", 0)),
                    "doses_unica": int(d.get("_d_unica", 0)),
                    "estabelecimentos_vacinando": len(mun_cnes.get(m6, set())),
                    "atraso_medio_rnds_dias": avg_delay,
                }
            )
        df_mun = pd.DataFrame(mun_rows)

        ubs_rows = []
        for (m6, cnes_val), d in ubs_stats.items():
            nat_l, tipo_l = ubs_meta.get((m6, cnes_val), ("SUS", "Não informado"))
            ubs_rows.append(
                {
                    "ano": year,
                    "mes": month,
                    "codigo_ibge_6": m6,
                    "codigo_cnes": cnes_val,
                    "natureza": nat_l,
                    "tipo_estabelecimento": tipo_l,
                    "doses_total": int(d.get("_one", 0)),
                    "doses_rotina": int(d.get("_is_rotina", 0)),
                    "doses_campanha": int(d.get("_is_camp", 0)),
                    "doses_fim_de_semana": int(d.get("_is_fds", 0)),
                    "doses_0_4": int(d.get("_a_0_4", 0)),
                    "doses_5_11": int(d.get("_a_5_11", 0)),
                    "doses_12_17": int(d.get("_a_12_17", 0)),
                    "doses_18_59": int(d.get("_a_18_59", 0)),
                    "doses_60_mais": int(d.get("_a_60", 0)),
                    "doses_gestante_puerpera": int(d.get("_is_gest", 0)),
                }
            )
        df_ubs = pd.DataFrame(ubs_rows)

        df_vac_mun = pd.DataFrame(
            [{"ano": year, "mes": month, "codigo_ibge_6": m6, "vacina": v, "doses": c} for (m6, v), c in vac_mun.items()]
        )
        df_vac_ubs = pd.DataFrame(
            [
                {"ano": year, "mes": month, "codigo_ibge_6": m6, "codigo_cnes": cnes_val, "vacina": v, "doses": c}
                for (m6, cnes_val, v), c in vac_ubs.items()
            ]
        )

        paths = _partition_paths(year, month)
        _write_parquet_atomic(df_mun, paths["municipios"])
        _write_parquet_atomic(df_ubs, paths["ubs"])
        _write_parquet_atomic(df_vac_mun, paths["vacinas_mun"])
        _write_parquet_atomic(df_vac_ubs, paths["vacinas_ubs"])

        elapsed = time.time() - t0
        print(
            f"    [ok] Partição {year}/{month:02d} salva em {elapsed:.1f}s | "
            f"BR={total_br:,} | SP={total_sp:,} | UBS={len(df_ubs):,} | Vac×UBS={len(df_vac_ubs):,}"
        )
        return {
            "ano": year,
            "mes": month,
            "doses_br": int(total_br),
            "doses_sp": int(total_sp),
            "municipios_sp": int(len(df_mun)),
            "estabelecimentos_sp": int(len(df_ubs)),
        }
    finally:
        # Remove o ZIP bruto após processar para não encher o disco (mantém apenas se já existia antes ou --keep-zips)
        if not keep_zips and not preexisted and zip_path.exists():
            zip_path.unlink(missing_ok=True)
            print(f"    [clean] Removido ZIP temporário {zip_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ETL histórico particionado do PNI (2020–2026) para SP.")
    parser.add_argument("--preset", choices=["quarterly", "all"], default="quarterly", help="quarterly (Jan/Abr/Jul/Out) ou all (todos os meses)")
    parser.add_argument("--years", default="2020-2026", help="Intervalo de anos (ex: 2020-2026 ou 2022,2023)")
    parser.add_argument("--months", default=None, help="Meses separados por vírgula (ex: 1,4,7,10)")
    parser.add_argument("--keep-zips", action="store_true", help="Mantém os arquivos ZIP brutos em data/raw/")
    parser.add_argument("--force", action="store_true", help="Reprocessa mesmo partições já existentes")
    args = parser.parse_args()

    if "-" in args.years:
        y1, y2 = [int(x) for x in args.years.split("-")]
        years = list(range(y1, y2 + 1))
    else:
        years = [int(x) for x in args.years.split(",")]

    if args.months:
        months = [int(x) for x in args.months.split(",")]
    elif args.preset == "all":
        months = list(range(1, 13))
    else:
        months = [1, 4, 7, 10]

    # Monta lista de (ano, mes) ignorando dez/2026 que ainda não existe
    targets = [(y, m) for y in years for m in months if not (y == 2026 and m > 11)]

    print(f"=== ETL HISTÓRICO PARTICIONADO PNI (SP) — {len(targets)} competências ({years[0]}–{years[-1]}) ===")
    t_all = time.time()
    processed_log = []

    for idx, (y, m) in enumerate(targets, 1):
        if _is_partition_done(y, m) and not args.force:
            print(f"[{idx:02d}/{len(targets):02d}] {y}/{m:02d} -> [skip] Partição já concluída")
            continue

        print(f"\n[{idx:02d}/{len(targets):02d}] Processando {y}/{m:02d} ({MONTH_NUM_TO_SLUG[m]}_{y})...")
        info = process_month(y, m, keep_zips=args.keep_zips)
        if info:
            processed_log.append(info)

    # Salva manifesto do histórico particionado descobrindo anos existentes dinamicamente
    now_utc = datetime.now(timezone.utc)
    max_year = max(max(years), now_utc.year)
    mun_root = PNI_HIST_DIR / "municipios"
    if mun_root.exists():
        for p in mun_root.glob("ano=*"):
            try:
                max_year = max(max_year, int(p.name.split("=")[1]))
            except (IndexError, ValueError):
                pass
    done_partitions = [
        {"ano": y, "mes": m}
        for y in range(2020, max_year + 1)
        for m in range(1, 13)
        if _is_partition_done(y, m)
    ]
    manifest = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_partitions_ready": len(done_partitions),
        "partitions": done_partitions,
        "tables": list(TABLES),
    }
    PNI_HIST_DIR.mkdir(parents=True, exist_ok=True)
    (PNI_HIST_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Calcula tamanho final em disco das partições Parquet
    total_bytes = sum(p.stat().st_size for p in PNI_HIST_DIR.rglob("*.parquet"))
    print("\n" + "=" * 76)
    print(f"HISTÓRICO PARTICIONADO CONCLUÍDO em {(time.time()-t_all)/60:.1f} min!")
    print(f"Partições prontas: {len(done_partitions)} | Espaço final em Parquet: {total_bytes/1e6:.2f} MB")
    print("=" * 76)


if __name__ == "__main__":
    main()
