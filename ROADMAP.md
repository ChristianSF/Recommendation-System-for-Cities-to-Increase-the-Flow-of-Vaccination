# Roadmap — VacinaSP AI

Página única com as frentes do projeto, o estado de cada uma e o que vem a seguir.
Atualize ao fechar cada PR.

_Última atualização: 20/12/2026_

---

## Frentes

| Frente | Objetivo | Onde fica | Estado |
|---|---|---|---|
| **A. Plataforma** | App Streamlit para gestores: IPV, mapas, E2SFCA, MCLP, Consulta de UBS, plano com IA | `app.py`, `src/`, `scripts/etl/`, `scripts/capital/` | Funcional (PRs #1–#9) |
| **B. Artigo** | **Um** artigo sobre LLM + saúde pública + análise geoespacial: auditoria da fidelidade de planos gerados por LLM a partir de indicadores espaciais determinísticos | `scripts/paper/`, `docs/paper/`, `src/llm_faithfulness.py` | Revisão de literatura feita; experimentos por fazer |

**Regra de prioridade:** o que alimenta o artigo vem primeiro. Melhorias isoladas da plataforma (IPV, E2SFCA, MCLP) entram quando também fortalecem o artigo.

**Venues-alvo do artigo:** BRACIS (prazo do main track de 2027 provavelmente em meados de abril — confirmar no CFP) ou CSBC/SBCAS (SBC).

---

## B. Artigo — próximos passos

Detalhes e referências em [`docs/paper/melhorias_literatura.md`](docs/paper/melhorias_literatura.md) (os números entre parênteses são os itens de lá).

| # | Tarefa | Arquivos | Esforço | Status |
|---|---|---|---|---|
| 1 | Medir **omissão** no plano do LLM: alertas determinísticos e principal gargalo foram citados? (3) | `src/llm_faithfulness.py` | horas | ⬜ |
| 2 | **Ablação "sem dados"** e comparação com modelos abertos (4) | `scripts/paper/evaluate_llm_faithfulness.py` | dias | ⬜ |
| 3 | **Suavização Bayesiana Empírica** das taxas antes do IPV e do LISA (1) | `src/priority_index.py`, `src/spatial_stats.py` | horas | ⬜ |
| 4 | Corrigir o **efeito de borda** do E2SFCA (2) | `src/census_e2sfca.py` | horas | ⬜ |
| 5 | Incerteza completa do IPV + índices de Sobol (5) | `src/priority_index.py` | dias | ⬜ |
| 6 | Validação preditiva do IPV com a série histórica do PNI (6) | novo script em `scripts/paper/` | dias | ⬜ |
| 7 | Decidir se entra um **desfecho hospitalar** (internações por doença imunoprevenível, SIH/SUS) como validação externa — se sim, script público próprio em `scripts/paper/` | — | dias | ❓ decidir |
| 8 | Escrever o artigo (estrutura, figuras, tabelas) | `docs/paper/` | semanas | ⬜ |

## A. Plataforma — backlog

Sem prioridade alta agora. Itens que podem vir depois do artigo:

- Denominadores por público-alvo no ritmo vacinal e no E2SFCA (7)
- Competição entre UBS (3SFCA/BFCA) e capacidade real da oferta (8)
- MCLP com candidatos viáveis e objetivo de equidade (9)
- Pares de "desvio positivo" no benchmark kNN (10)
- Tempo real de deslocamento (r5r) e validação contra o AOP/IPEA (11)
- Avaliação humana dos planos por gestores (12)

---

## Organização do repositório

```text
scripts/etl/       pipeline de dados que alimenta o app
scripts/capital/   análises intra-municipais da Capital SP
scripts/paper/     experimentos e figuras do artigo
docs/paper/        referências, revisão de literatura e (depois) o texto do artigo
src/               núcleo: índices, estatística espacial, otimização, LLM, interface
```

## Concluído

| Data | Entrega | PR |
|---|---|---|
| 04/12/2026 | IPV, robustez dos pesos, auditoria do LLM | #2 |
| 04/12/2026 | MCLP para salas de vacina na Capital + notebook Colab | #3 |
| 06/12/2026 | Consulta de UBS; correções de coordenadas e ETL | #5, #6 |
| 06/12/2026 | Interface modularizada; pirâmide etária IBGE | #7, #8 |
| 06/12/2026 | Página de Consulta de UBS | #9 |
| 20/12/2026 | Revisão de melhorias sugeridas pela literatura | #10 |
| 20/12/2026 | Reorganização do repositório por frente + este roadmap | — |
