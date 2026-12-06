"""Auditoria de fidelidade numérica dos planos de ação gerados pelo LLM (Gemini).

Pergunta respondida: *todo número que o modelo escreveu no plano existe nos dados que ele recebeu?*

Pipeline
--------
1. **Extração de alegações numéricas** de todos os campos textuais do plano
   (resumo, pontos fortes, gargalos, ações e benchmark), com suporte ao formato
   pt-BR ("1.351.284", "70,8", "R$ 1.234,56", "24 mil", "1,35 milhão", "45%").
2. **Verificação** de cada alegação contra o JSON enviado ao modelo (payload):
   - ``exato``: coincide com algum valor do payload, dentro da precisão com que foi escrito
     (ex.: "24 mil" casa com 24.161; "70,8" casa com 70,8);
   - ``derivado``: coincide com uma operação simples entre dois valores do payload
     que medem o **mesmo indicador** (ex.: município × mediana estadual × cidade similar):
     diferença, razão, diferença percentual — e razão contra os parâmetros do MS;
   - ``nao_verificado``: não encontrado → candidato a alucinação, para revisão humana;
   - ``projecao``: números em ``impacto_esperado`` (metas/estimativas) — listados, fora do escore;
   - ``ignorado``: anos, enumerações pequenas (≤ 10), unidades ("por 100 mil hab.",
     "24h") e constantes de domínio — não entram no escore.
3. **Métricas**: taxa de fidelidade = (exato + derivado) / (alegações avaliadas);
   fração de ações cuja ``justificativa_dados`` cita ao menos um número verificado;
   e **taxa de acerto ao acaso** (modelo nulo): os mesmos números perturbados
   aleatoriamente (±10–50%) são verificados do mesmo jeito, estimando quanto da
   fidelidade poderia ocorrer por coincidência — e a **fidelidade ajustada**
   (obs − acaso) / (100 − acaso), análoga ao kappa de Cohen.

A verificação respeita o tipo da alegação: "45%" só é aceito se casar com um campo
percentual (ou diferença percentual), "R$ 1.234" só com campos monetários.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from src.config import MS_CRITICAL_HAB_PER_UBS, MS_MAX_HAB_PER_UBS, MS_WARNING_HAB_PER_UBS

# Constantes de domínio que podem aparecer legitimamente sem estar no payload
DOMAIN_CONSTANTS = {
    645.0,  # municípios de SP
    MS_WARNING_HAB_PER_UBS,
    MS_MAX_HAB_PER_UBS,
    MS_CRITICAL_HAB_PER_UBS,
}

SCALE_WORDS = {
    "mil": 1e3,
    "k": 1e3,
    "milhão": 1e6,
    "milhao": 1e6,
    "milhões": 1e6,
    "milhoes": 1e6,
    "mi": 1e6,
    "bilhão": 1e9,
    "bilhao": 1e9,
    "bilhões": 1e9,
    "bilhoes": 1e9,
    "bi": 1e9,
}

_LETTER = r"A-Za-zÀ-ÿ"
NUMBER_RE = re.compile(
    rf"(?<![{_LETTER}\d])(?<![{_LETTER}]-)"  # não colado a letras (H1N1, COVID-19, D1)
    r"(\d[\d.,]*\d|\d)"
    rf"(?:\s?(milhões|milhoes|milhão|milhao|bilhões|bilhoes|bilhão|bilhao|mil|mi|bi|k)(?![{_LETTER}]))?"
    r"(\s?%)?"
    rf"(h(?![{_LETTER}]))?"
)

UNIT_PREFIX_RE = re.compile(r"(por|/|a cada)\s*$", re.IGNORECASE)

TEXT_FIELDS = ["resumo_executivo", "pontos_fortes", "gargalos_identificados", "insights_benchmark"]
ACTION_TEXT_FIELDS = ["titulo", "descricao", "justificativa_dados", "impacto_esperado"]


@dataclass
class NumericClaim:
    campo: str
    texto: str
    valor: float
    tolerancia: float
    contexto: str
    tipo: str = "num"  # num | pct | brl
    status: str = "nao_verificado"
    fonte: str = ""


@dataclass
class FaithfulnessReport:
    claims: pd.DataFrame
    n_avaliadas: int
    n_exato: int
    n_derivado: int
    n_nao_verificado: int
    n_ignorado: int
    n_projecao: int
    fidelidade_pct: float | None
    acoes_fundamentadas_pct: float | None
    taxa_acaso_pct: float | None
    fidelidade_ajustada_pct: float | None = None
    detalhes: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "n_avaliadas": self.n_avaliadas,
            "n_exato": self.n_exato,
            "n_derivado": self.n_derivado,
            "n_nao_verificado": self.n_nao_verificado,
            "n_ignorado": self.n_ignorado,
            "n_projecao": self.n_projecao,
            "fidelidade_pct": self.fidelidade_pct,
            "acoes_fundamentadas_pct": self.acoes_fundamentadas_pct,
            "taxa_acaso_pct": self.taxa_acaso_pct,
            "fidelidade_ajustada_pct": self.fidelidade_ajustada_pct,
        }


# ---------------------------------------------------------------------------
# 1. Interpretação de números em pt-BR (e en-US, por robustez)
# ---------------------------------------------------------------------------


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def parse_number_candidates(token: str) -> list[tuple[float, float]]:
    """Retorna interpretações possíveis (valor, tolerância de arredondamento) de um token numérico."""
    t = token.strip(".,")
    if not t:
        return []
    cands: list[str] = []
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            cands.append(t.replace(".", "").replace(",", "."))  # pt-BR 1.234,56
        else:
            cands.append(t.replace(",", ""))  # en-US 1,234.56
    elif "," in t:
        if re.fullmatch(r"\d{1,3}(,\d{3})+", t):
            cands += [t.replace(",", ""), t.replace(",", ".")]  # ambíguo: 1,234 (en) ou 1,234 (pt decimal)
        else:
            cands.append(t.replace(",", "."))
    elif "." in t:
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
            cands += [t.replace(".", "")]  # pt-BR milhar: 24.161
            if t.count(".") == 1:
                cands.append(t)  # ou decimal en-US: 24.161
        else:
            cands.append(t if t.count(".") == 1 else t.replace(".", ""))
    else:
        cands.append(t)

    out = []
    for c in dict.fromkeys(cands):
        try:
            out.append((float(c), 0.5 * 10 ** (-_decimals(c))))
        except ValueError:
            continue
    return out


def extract_claims(text: str, campo: str) -> list[NumericClaim]:
    """Extrai alegações numéricas de um texto livre."""
    claims: list[NumericClaim] = []
    for m in NUMBER_RE.finditer(text or ""):
        token, scale_word, pct, hour = m.group(1), m.group(2), m.group(3), m.group(4)
        scale = SCALE_WORDS.get((scale_word or "").lower(), 1.0)
        start, end = max(0, m.start() - 45), min(len(text), m.end() + 45)
        contexto = text[start:end].replace("\n", " ").strip()
        cands = parse_number_candidates(token)
        if not cands:
            continue
        value, tol = cands[0]
        prefix = text[max(0, m.start() - 12) : m.start()]
        tipo = "pct" if pct else ("brl" if re.search(r"R\$\s*$", prefix) else "num")
        claim = NumericClaim(
            campo=campo,
            texto=m.group(0).strip(),
            valor=value * scale,
            tolerancia=tol * scale,
            contexto=contexto,
            tipo=tipo,
        )
        claim._cands = [(v * scale, tl * scale) for v, tl in cands]  # type: ignore[attr-defined]
        is_plain_int = scale == 1.0 and not pct and re.fullmatch(r"\d+", token) is not None

        if hour:
            claim.status, claim.fonte = "ignorado", "unidade de tempo (h)"
        elif is_plain_int and tipo != "brl" and 1990 <= value <= 2035:
            claim.status, claim.fonte = "ignorado", "ano"
        elif is_plain_int and tipo != "brl" and value <= 10:
            claim.status, claim.fonte = "ignorado", "enumeração/contagem pequena"
        elif not pct and UNIT_PREFIX_RE.search(prefix) and value * scale in {100.0, 1000.0, 100000.0}:
            claim.status, claim.fonte = "ignorado", "unidade (por 1.000 / 100 mil hab.)"
        claims.append(claim)
    return claims


def extract_plan_claims(plan) -> list[NumericClaim]:
    """Extrai alegações de todos os campos textuais de um ``PlanoAcaoMunicipal``."""
    data = plan.model_dump() if hasattr(plan, "model_dump") else dict(plan)
    claims: list[NumericClaim] = []
    for f in TEXT_FIELDS:
        val = data.get(f)
        items = val if isinstance(val, list) else [val]
        for i, txt in enumerate(items):
            suffix = f"[{i + 1}]" if isinstance(val, list) else ""
            claims += extract_claims(str(txt or ""), f"{f}{suffix}")
    for i, acao in enumerate(data.get("plano_de_acao", []), 1):
        for f in ACTION_TEXT_FIELDS:
            claims += extract_claims(str(acao.get(f, "") or ""), f"acao[{i}].{f}")
    return claims


# ---------------------------------------------------------------------------
# 2. Valores de referência (payload) e valores derivados
# ---------------------------------------------------------------------------


def flatten_payload(obj, prefix: str = "") -> list[tuple[str, float]]:
    """Achata o payload em pares (caminho, valor numérico)."""
    out: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten_payload(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += flatten_payload(v, f"{prefix}[{i}]")
    elif isinstance(obj, bool) or obj is None:
        pass
    elif isinstance(obj, (int, float, np.integer, np.floating)) and np.isfinite(obj):
        out.append((prefix, float(obj)))
    return out


_KEY_NOISE = {
    "brl", "pct", "hab", "habitantes", "de", "e", "por", "sp", "645", "km2", "censo", "sus", "no", "mes",
    "2010", "2022", "2023", "2024", "2025", "2026",
}


def _indicator_tokens(path: str) -> frozenset[str]:
    leaf = re.sub(r"\[\d+\]", "", path.split(".")[-1])
    return frozenset(t for t in leaf.lower().split("_") if t and t not in _KEY_NOISE)


def _same_indicator(a: str, b: str) -> bool:
    ta, tb = _indicator_tokens(a), _indicator_tokens(b)
    # Exige o MESMO indicador (ex.: doses_por_1000_hab do município × mediana SP × cidade similar);
    # semelhança parcial (saúde × educação per capita) geraria comparações espúrias.
    return bool(ta) and ta == tb


def _kind(path: str) -> str:
    p = path.lower()
    if "(%)" in p or "pct" in p or "taxa_alfabetizacao" in p or "cobertura" in p:
        return "pct"
    if "brl" in p or "investimento" in p or "pib" in p:
        return "brl"
    return "num"


def build_reference_values(payload: dict) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Retorna (valores exatos, valores derivados) com a descrição da origem de cada um."""
    leaves = flatten_payload(payload)
    exact = [(p, abs(v)) for p, v in leaves] + [(f"constante:{c:g}", c) for c in DOMAIN_CONSTANTS]

    derived: list[tuple[str, float]] = []
    for (pa, a), (pb, b) in combinations(leaves, 2):
        if pa == pb or not _same_indicator(pa, pb):
            continue
        derived.append((f"|{pa} − {pb}|", abs(a - b)))
        for (px, x), (py, y) in (((pa, a), (pb, b)), ((pb, b), (pa, a))):
            if y:
                derived.append((f"{px} / {py}", abs(x / y)))
                derived.append((f"({px} − {py}) / {py} (%)", abs((x - y) / y * 100)))
    # Razão hab/UBS contra parâmetros do Ministério da Saúde
    for p, v in leaves:
        if "hab_por_ubs" in p or "habitantes_por_ubs" in p:
            for ref in (MS_WARNING_HAB_PER_UBS, MS_MAX_HAB_PER_UBS, MS_CRITICAL_HAB_PER_UBS):
                derived.append((f"{p} / MS {ref}", v / ref))
                derived.append((f"({p} − MS {ref}) / MS {ref} (%)", abs((v - ref) / ref * 100)))
    return exact, derived


def _match(value: float, tol: float, refs_sorted: np.ndarray, labels_sorted: list[str]) -> str | None:
    """Busca um valor de referência dentro da tolerância (arredondamento + 0,05% relativo)."""
    v = abs(value)
    t = tol + 5e-4 * v + 1e-9
    lo, hi = np.searchsorted(refs_sorted, [v - t, v + t])
    if hi > lo:
        best = lo + int(np.argmin(np.abs(refs_sorted[lo:hi] - v)))
        return labels_sorted[best]
    return None


# Tipos de referência aceitos para cada tipo de alegação:
# "45%" só casa com campos percentuais ou diferenças percentuais; "R$ 1.234" só com campos monetários;
# números sem unidade casam com contagens/taxas e valores monetários (o "R$" é às vezes omitido).
ACCEPTED_KINDS = {"pct": {"pct"}, "brl": {"brl"}, "num": {"num", "brl"}}


class _RefIndex:
    def __init__(self, refs: list[tuple[str, float]]):
        self.by_kind: dict[str, tuple[np.ndarray, list[str]]] = {}
        for kind in ("num", "pct", "brl"):
            sub = sorted((v, lbl) for lbl, v in refs if _kind(lbl) == kind)
            self.by_kind[kind] = (np.array([v for v, _ in sub], dtype=float), [lbl for _, lbl in sub])

    def find(self, value: float, tol: float, tipo: str = "num") -> str | None:
        for kind in ACCEPTED_KINDS.get(tipo, {"num"}):
            vals, labels = self.by_kind[kind]
            if len(vals):
                hit = _match(value, tol, vals, labels)
                if hit:
                    return hit
        return None


# ---------------------------------------------------------------------------
# 3. Auditoria
# ---------------------------------------------------------------------------


def _verify(claim: NumericClaim, exact_idx: _RefIndex, derived_idx: _RefIndex) -> tuple[str, str]:
    cands = getattr(claim, "_cands", [(claim.valor, claim.tolerancia)])
    for v, tol in cands:
        src = exact_idx.find(v, tol, claim.tipo)
        if src:
            return "exato", src
    for v, tol in cands:
        src = derived_idx.find(v, tol, claim.tipo)
        if src:
            return "derivado", src
    return "nao_verificado", ""


def audit_plan_faithfulness(plan, payload: dict, n_null: int = 20, seed: int = 42) -> FaithfulnessReport:
    """Audita a fidelidade numérica de um plano de ação ao payload enviado ao LLM."""
    claims = extract_plan_claims(plan)
    exact, derived = build_reference_values(payload)
    exact_idx, derived_idx = _RefIndex(exact), _RefIndex(derived)

    for c in claims:
        if c.status == "ignorado":
            continue
        if c.campo.endswith("impacto_esperado"):
            # Metas/projeções ("aumentar em 15%") não são fatos dos dados: listadas à parte, fora do escore
            c.status, c.fonte = "projecao", "estimativa de impacto (não auditável nos dados)"
            continue
        c.status, c.fonte = _verify(c, exact_idx, derived_idx)

    scored = [c for c in claims if c.status not in ("ignorado", "projecao")]
    n_exato = sum(c.status == "exato" for c in scored)
    n_der = sum(c.status == "derivado" for c in scored)
    n_nv = sum(c.status == "nao_verificado" for c in scored)
    fidelidade = round(100 * (n_exato + n_der) / len(scored), 1) if scored else None

    # Ações cuja justificativa cita ao menos um número verificado
    data = plan.model_dump() if hasattr(plan, "model_dump") else dict(plan)
    n_acoes = len(data.get("plano_de_acao", []))
    grounded = {
        c.campo.split(".")[0]
        for c in scored
        if c.campo.endswith("justificativa_dados") and c.status in ("exato", "derivado")
    }
    acoes_pct = round(100 * len(grounded) / n_acoes, 1) if n_acoes else None

    # Modelo nulo: números perturbados aleatoriamente (±10–50%) mantendo a precisão escrita
    taxa_acaso = None
    if scored:
        rng = np.random.default_rng(seed)
        hits = total = 0
        for _ in range(n_null):
            for c in scored:
                factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.10, 0.50)
                v = c.valor * factor
                st, _src = _verify(
                    NumericClaim(c.campo, c.texto, v, c.tolerancia, c.contexto, c.tipo), exact_idx, derived_idx
                )
                hits += st != "nao_verificado"
                total += 1
        taxa_acaso = round(100 * hits / total, 1)

    # Fidelidade corrigida pelo acaso (análoga ao kappa de Cohen): (obs − acaso) / (100 − acaso)
    ajustada = None
    if fidelidade is not None and taxa_acaso is not None and taxa_acaso < 100:
        ajustada = round(100 * (fidelidade - taxa_acaso) / (100 - taxa_acaso), 1)

    df = pd.DataFrame(
        [
            {
                "campo": c.campo,
                "numero": c.texto,
                "valor": c.valor,
                "tipo": c.tipo,
                "status": c.status,
                "fonte_no_payload": c.fonte,
                "contexto": c.contexto,
            }
            for c in claims
        ],
        columns=["campo", "numero", "valor", "tipo", "status", "fonte_no_payload", "contexto"],
    )
    return FaithfulnessReport(
        claims=df,
        n_avaliadas=len(scored),
        n_exato=n_exato,
        n_derivado=n_der,
        n_nao_verificado=n_nv,
        n_ignorado=sum(c.status == "ignorado" for c in claims),
        n_projecao=sum(c.status == "projecao" for c in claims),
        fidelidade_pct=fidelidade,
        acoes_fundamentadas_pct=acoes_pct,
        taxa_acaso_pct=taxa_acaso,
        fidelidade_ajustada_pct=ajustada,
        detalhes={"n_ref_exatos": len(exact), "n_ref_derivados": len(derived), "n_acoes": n_acoes},
    )
