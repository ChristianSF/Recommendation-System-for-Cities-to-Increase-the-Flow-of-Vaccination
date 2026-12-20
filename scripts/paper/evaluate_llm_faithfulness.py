"""Avaliação em lote da fidelidade numérica dos planos de ação gerados pelo Gemini.

Para uma amostra estratificada de municípios (por porte populacional), o script:
1. monta exatamente o mesmo payload JSON que o app envia ao Gemini;
2. gera o plano de ação (structured output Pydantic);
3. audita cada número citado no plano contra o payload (``src/llm_faithfulness.py``);
4. salva planos, alegações e um resumo agregado em ``data/processed/llm_eval/``.

Uso:
    python scripts/paper/evaluate_llm_faithfulness.py --n 40 --model gemini-2.5-flash
    python scripts/paper/evaluate_llm_faithfulness.py --cidades "Guarulhos" "Serra Azul"
    python scripts/paper/evaluate_llm_faithfulness.py --reauditar   # reaudita planos já salvos, sem chamar a API

Requer GEMINI_API_KEY no ambiente ou no .env (exceto com --reauditar).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
import streamlit  # noqa: E402,F401  (cria os loggers antes de silenciá-los)

# Fora do `streamlit run`, cada @st.cache_data avisa "No runtime found": silencia esse ruído
logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

from src.config import DEFAULT_GEMINI_MODEL  # noqa: E402
from src.data_loader import (  # noqa: E402
    load_metadata,
    load_municipios,
    load_pni_vaccines,
    load_sp_geometries,
    load_ubs,
)
from src.geo_analysis import analyze_city_spatial  # noqa: E402
from src.llm_advisor import (  # noqa: E402
    PlanoAcaoMunicipal,
    build_city_context_payload,
    compute_state_medians,
    generate_gemini_action_plan,
)
from src.llm_faithfulness import audit_plan_faithfulness  # noqa: E402
from src.similarity import find_similar_cities  # noqa: E402

OUT_DIR = ROOT_DIR / "data" / "processed" / "llm_eval"


def build_payload(city_name: str, mun: pd.DataFrame, ubs: pd.DataFrame, vac: pd.DataFrame, geo, medians: dict, period: str) -> dict:
    row = mun[mun["municipio"] == city_name].iloc[0]
    cod, cod6 = int(row["codigo_ibge"]), int(row["codigo_ibge_6"])
    spatial = analyze_city_spatial(
        city_gdf_wgs84=geo[geo["codigo_ibge"] == cod],
        city_ubs_df=ubs[ubs["codigo_ibge_6"] == cod6].copy(),
        population=float(row["populacao_estimada_2026"]),
    )
    return build_city_context_payload(
        city_row=row,
        spatial=spatial,
        peers_df=find_similar_cities(mun, codigo_ibge=cod, top_k=5),
        top_vaccines_df=vac[vac["codigo_ibge_6"] == cod6].copy(),
        state_medians=medians,
        pni_period_label=period,
    )


def stratified_sample(mun: pd.DataFrame, n: int, seed: int) -> list[str]:
    per_tier = max(1, n // mun["porte_populacional"].nunique())
    return (
        mun.groupby("porte_populacional", group_keys=False)
        .apply(lambda g: g.sample(min(per_tier, len(g)), random_state=seed))["municipio"]
        .tolist()
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="Tamanho da amostra estratificada por porte (padrão: 40).")
    ap.add_argument("--cidades", nargs="*", help="Lista explícita de municípios (ignora --n).")
    ap.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pausa", type=float, default=4.0, help="Segundos entre chamadas (limite de taxa da API).")
    ap.add_argument("--reauditar", action="store_true", help="Reaudita os planos já salvos, sem chamar a API.")
    args = ap.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    run_dir = OUT_DIR / args.model
    (run_dir / "planos").mkdir(parents=True, exist_ok=True)

    mun = load_municipios()
    if args.reauditar:
        cities = sorted(p.stem for p in (run_dir / "planos").glob("*.json"))
    else:
        cities = args.cidades or stratified_sample(mun, args.n, args.seed)

    ubs, vac, geo = load_ubs(), load_pni_vaccines(), load_sp_geometries()
    medians = compute_state_medians(mun)
    period = load_metadata().get("pni", {}).get("period", "out_2026").replace("_", "/").upper()

    summaries, all_claims = [], []
    for i, city in enumerate(cities, 1):
        plan_file = run_dir / "planos" / f"{city}.json"
        try:
            if plan_file.exists():
                saved = json.loads(plan_file.read_text(encoding="utf-8"))
                payload, plan = saved["payload"], PlanoAcaoMunicipal.model_validate(saved["plano"])
            else:
                payload = build_payload(city, mun, ubs, vac, geo, medians, period)
                plan = generate_gemini_action_plan(payload, model_name=args.model)
                plan_file.write_text(
                    json.dumps({"payload": payload, "plano": plan.model_dump()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                time.sleep(args.pausa)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}/{len(cities)}] {city}: ERRO — {exc}")
            continue

        rep = audit_plan_faithfulness(plan, payload)
        porte = mun.loc[mun["municipio"] == city, "porte_populacional"].iloc[0]
        summaries.append({"municipio": city, "porte": porte, **rep.as_dict()})
        all_claims.append(rep.claims.assign(municipio=city))
        print(
            f"[{i}/{len(cities)}] {city}: fidelidade {rep.fidelidade_pct}% "
            f"({rep.n_exato} exatos, {rep.n_derivado} derivados, {rep.n_nao_verificado} não verificados)"
        )

    if not summaries:
        print("Nenhum plano avaliado.")
        return

    resumo = pd.DataFrame(summaries)
    claims = pd.concat(all_claims, ignore_index=True)
    resumo.to_csv(run_dir / "resumo_por_municipio.csv", index=False, encoding="utf-8")
    claims.to_csv(run_dir / "alegacoes_numericas.csv", index=False, encoding="utf-8")

    scored = claims[~claims["status"].isin(["ignorado", "projecao"])]
    agg = {
        "modelo": args.model,
        "n_planos": len(resumo),
        "n_alegacoes_avaliadas": int(len(scored)),
        "fidelidade_global_pct": round(100 * scored["status"].isin(["exato", "derivado"]).mean(), 1),
        "pct_exato": round(100 * (scored["status"] == "exato").mean(), 1),
        "pct_derivado": round(100 * (scored["status"] == "derivado").mean(), 1),
        "pct_nao_verificado": round(100 * (scored["status"] == "nao_verificado").mean(), 1),
        "fidelidade_por_plano_mediana": float(resumo["fidelidade_pct"].median()),
        "planos_100pct_fieis": int((resumo["fidelidade_pct"] == 100).sum()),
        "acoes_fundamentadas_pct_media": round(float(resumo["acoes_fundamentadas_pct"].mean()), 1),
        "taxa_acaso_pct_media": round(float(resumo["taxa_acaso_pct"].mean()), 1),
        "fidelidade_ajustada_pct_mediana": float(resumo["fidelidade_ajustada_pct"].median()),
        "n_projecoes": int((claims["status"] == "projecao").sum()),
        "fidelidade_por_porte": resumo.groupby("porte")["fidelidade_pct"].median().round(1).to_dict(),
    }
    (run_dir / "resumo_agregado.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(agg, ensure_ascii=False, indent=2))
    print(f"\nArquivos salvos em {run_dir}")


if __name__ == "__main__":
    main()
