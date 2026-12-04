"""ETL de Saúde Suplementar (ANS — Dados Abertos) para População Exclusivamente SUS-Dependente.

Fonte oficial:
    Agência Nacional de Saúde Suplementar (ANS) — Informações Consolidadas de Beneficiários
    URL: https://dadosabertos.ans.gov.br/FTP/PDA/informacoes_consolidadas_de_beneficiarios-024/

Critério metodológico (padrão ANS / Saúde Coletiva):
- Considera exclusivamente planos de cobertura `Médico-hospitalar` (exclui planos
  exclusivamente odontológicos, pois seus beneficiários continuam dependentes do SUS
  para atenção básica e vacinação).
- Agrega `QT_BENEFICIARIO_ATIVO` por `CD_MUNICIPIO` (código IBGE 6 dígitos) em SP.
- Calcula:
  * `beneficiarios_ans_med`: total de vínculos médico-hospitalares ativos
  * `cobertura_privada_ans_bruta_pct`: razão bruta vínculos / população IBGE 2026 (%)
  * `cobertura_privada_ans_pct`: taxa ajustada limitada ao teto de 95% (corrige
    múltiplos vínculos/duplicidade cadastral em polos corporativos como Barueri)
  * `populacao_sus_dependente`: população estimada exclusivamente dependente do SUS
  * `hab_sus_por_ubs`: pressão real sobre a rede SUS (hab. SUS-dependentes / UBS)

Enriquece `data/processed/sp_municipios_indicadores.csv` e atualiza `data/processed/metadata.json`.
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, METADATA_FILE, MUNICIPIOS_FILE

ANS_COMPETENCIA = "202609"
ANS_ZIP_NAME = "pda-024-icb-SP-2026_09.zip"
ANS_ZIP_URL = (
    f"https://dadosabertos.ans.gov.br/FTP/PDA/informacoes_consolidadas_de_beneficiarios-024/"
    f"{ANS_COMPETENCIA}/{ANS_ZIP_NAME}"
)
MAX_PRIVATE_COVERAGE_PCT = 95.0


def ensure_ans_zip() -> Path:
    """Garante presença do arquivo oficial da ANS em data/raw/."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_RAW_DIR / ANS_ZIP_NAME
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache] Reutilizando {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    print(f"  [download] Baixando {ANS_ZIP_URL} ...")
    tmp = dest.with_suffix(".zip.part")
    with requests.get(ANS_ZIP_URL, stream=True, timeout=300, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"  [ok] Salvo {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def aggregate_ans_sp(zip_path: Path) -> tuple[pd.DataFrame, dict]:
    """Lê o CSV consolidado da ANS em streaming e agrega beneficiários médico-hospitalares por município SP."""
    t0 = time.time()
    med_by_mun: Counter[int] = Counter()
    odonto_by_mun: Counter[int] = Counter()
    total_rows = 0
    med_rows = 0

    with zipfile.ZipFile(zip_path) as z:
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"Nenhum CSV encontrado em {zip_path.name}")
        csv_name = csv_names[0]

        with z.open(csv_name) as f:
            reader = pd.read_csv(
                f,
                sep=";",
                encoding="utf-8",
                usecols=["CD_MUNICIPIO", "COBERTURA_ASSIST_PLAN", "QT_BENEFICIARIO_ATIVO"],
                dtype={"CD_MUNICIPIO": str, "COBERTURA_ASSIST_PLAN": str},
                chunksize=300_000,
                on_bad_lines="skip",
            )
            for chunk in reader:
                total_rows += len(chunk)
                chunk["QT_BENEFICIARIO_ATIVO"] = pd.to_numeric(
                    chunk["QT_BENEFICIARIO_ATIVO"], errors="coerce"
                ).fillna(0).astype(int)
                chunk["CD_MUNICIPIO"] = chunk["CD_MUNICIPIO"].fillna("").str.strip()
                valid = chunk[chunk["CD_MUNICIPIO"].str.startswith("35") & (chunk["CD_MUNICIPIO"].str.len() == 6)]
                if valid.empty:
                    continue

                cov = valid["COBERTURA_ASSIST_PLAN"].fillna("").str.lower()
                is_med = cov.str.contains("dico", regex=False)  # Médico-hospitalar
                is_odonto = cov.str.contains("odont", regex=False)

                sub_med = valid.loc[is_med]
                med_rows += len(sub_med)
                if not sub_med.empty:
                    for m6, val in sub_med.groupby("CD_MUNICIPIO")["QT_BENEFICIARIO_ATIVO"].sum().items():
                        med_by_mun[int(m6)] += int(val)

                sub_od = valid.loc[is_odonto]
                if not sub_od.empty:
                    for m6, val in sub_od.groupby("CD_MUNICIPIO")["QT_BENEFICIARIO_ATIVO"].sum().items():
                        odonto_by_mun[int(m6)] += int(val)

    all_muns = sorted(set(med_by_mun.keys()) | set(odonto_by_mun.keys()))
    df_ans = pd.DataFrame(
        [
            {
                "codigo_ibge_6": m6,
                "beneficiarios_ans_med": int(med_by_mun.get(m6, 0)),
                "beneficiarios_ans_odonto": int(odonto_by_mun.get(m6, 0)),
            }
            for m6 in all_muns
        ]
    )
    stats = {
        "competencia": ANS_COMPETENCIA,
        "source_url": ANS_ZIP_URL,
        "total_rows_sp_csv": int(total_rows),
        "med_rows_sp_csv": int(med_rows),
        "municipios_sp_com_ans": int(len(df_ans)),
        "total_beneficiarios_med_sp": int(df_ans["beneficiarios_ans_med"].sum()),
        "total_beneficiarios_odonto_sp": int(df_ans["beneficiarios_ans_odonto"].sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [ok] ANS agregada em {stats['elapsed_s']}s | "
        f"{stats['municipios_sp_com_ans']} municípios | "
        f"Médico-hospitalar SP: {stats['total_beneficiarios_med_sp']:,}"
    )
    return df_ans, stats


def main() -> None:
    print("=== ENRIQUECIMENTO ANS (SAÚDE SUPLEMENTAR & POPULAÇÃO SUS-DEPENDENTE — SP) ===")
    if not MUNICIPIOS_FILE.exists():
        raise FileNotFoundError(f"Arquivo base não encontrado: {MUNICIPIOS_FILE}")

    zip_path = ensure_ans_zip()
    df_ans, ans_stats = aggregate_ans_sp(zip_path)

    mun_df = pd.read_csv(MUNICIPIOS_FILE, encoding="utf-8")
    # Remove colunas ANS antigas para idempotência
    ans_cols = [
        "beneficiarios_ans_med",
        "beneficiarios_ans_odonto",
        "cobertura_privada_ans_bruta_pct",
        "cobertura_privada_ans_pct",
        "populacao_sus_dependente",
        "hab_sus_por_ubs",
    ]
    mun_df = mun_df.drop(columns=[c for c in ans_cols if c in mun_df.columns])

    mun_df = mun_df.merge(df_ans, on="codigo_ibge_6", how="left")
    mun_df["beneficiarios_ans_med"] = mun_df["beneficiarios_ans_med"].fillna(0).astype(int)
    mun_df["beneficiarios_ans_odonto"] = mun_df["beneficiarios_ans_odonto"].fillna(0).astype(int)

    pop = pd.to_numeric(mun_df["populacao_estimada_2026"], errors="coerce").clip(lower=1)
    cov_bruta = (mun_df["beneficiarios_ans_med"] / pop) * 100.0
    cov_adj = cov_bruta.clip(lower=0.0, upper=MAX_PRIVATE_COVERAGE_PCT)

    mun_df["cobertura_privada_ans_bruta_pct"] = cov_bruta.round(2)
    mun_df["cobertura_privada_ans_pct"] = cov_adj.round(2)
    mun_df["populacao_sus_dependente"] = np.round(pop * (1.0 - cov_adj / 100.0)).astype(int)

    total_ubs = pd.to_numeric(mun_df["total_ubs_cnes"], errors="coerce")
    mun_df["hab_sus_por_ubs"] = np.where(
        total_ubs > 0,
        (mun_df["populacao_sus_dependente"] / total_ubs).round(1),
        np.nan,
    )

    mun_df.to_csv(MUNICIPIOS_FILE, index=False, encoding="utf-8")
    print(f"  [ok] Atualizado {MUNICIPIOS_FILE.name} ({len(mun_df)} municípios)")

    # Atualiza metadata.json
    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    meta.setdefault("sources", {})["ans_beneficiarios"] = ANS_ZIP_URL
    meta["ans"] = {
        **ans_stats,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "populacao_sus_dependente_sp": int(mun_df["populacao_sus_dependente"].sum()),
        "cobertura_privada_media_sp_pct": round(
            float(mun_df["beneficiarios_ans_med"].sum() / pop.sum() * 100.0), 2
        ),
        "municipios_acima_12k_hab_bruto": int((mun_df["hab_por_ubs"] > 12_000).sum()),
        "municipios_acima_12k_hab_sus": int((mun_df["hab_sus_por_ubs"] > 12_000).sum()),
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Resumo analítico
    print("\n--- RESUMO ANS (SP) ---")
    print(f"População SP 2026: {int(pop.sum()):,}")
    print(f"Beneficiários ANS (Médico-Hospitalar, Set/2026): {ans_stats['total_beneficiarios_med_sp']:,} ({meta['ans']['cobertura_privada_media_sp_pct']:.1f}%)")
    print(f"População Exclusivamente SUS-Dependente: {meta['ans']['populacao_sus_dependente_sp']:,}")
    print(f"Municípios > 12.000 hab./UBS (bruto): {meta['ans']['municipios_acima_12k_hab_bruto']}")
    print(f"Municípios > 12.000 hab. SUS-dep./UBS (ajustado ANS): {meta['ans']['municipios_acima_12k_hab_sus']}")
    top_over = (
        mun_df.dropna(subset=["hab_sus_por_ubs"])
        .sort_values("hab_sus_por_ubs", ascending=False)
        .head(10)[["municipio", "populacao_estimada_2026", "cobertura_privada_ans_pct", "hab_por_ubs", "hab_sus_por_ubs"]]
    )
    print("\nTop 10 maior sobrecarga REAL (hab. SUS-dependentes / UBS):")
    print(top_over.to_string(index=False))


if __name__ == "__main__":
    main()
