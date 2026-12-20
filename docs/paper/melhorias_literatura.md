# Melhorias sugeridas pela literatura — VacinaSP AI

Revisão módulo a módulo: o que o código faz hoje, o que a literatura recomenda e o que vale mudar.
Os números entre colchetes (ex.: [#11]) remetem a [`referencias.md`](referencias.md); as referências marcadas **(nova)** ainda não estão lá.

**Esforço:** 🟢 horas · 🟡 dias · 🔴 semanas  **Impacto no artigo:** ★ baixo · ★★ médio · ★★★ alto

---

## Prioridades (resumo)

| # | Melhoria | Módulo | Esforço | Impacto |
|---|---|---|---|---|
| 1 | Suavização Bayesiana Empírica das taxas antes do IPV e do LISA | `priority_index.py`, `spatial_stats.py` | 🟢 | ★★★ |
| 2 | Corrigir o efeito de borda do E2SFCA (UBS e setores dos municípios vizinhos) | `census_e2sfca.py` | 🟢 | ★★★ |
| 3 | Medir omissão no plano do LLM (alertas determinísticos e principal gargalo citados?) | `llm_faithfulness.py` | 🟢 | ★★★ |
| 4 | Ablação "sem dados" do LLM + comparação com modelos abertos | `evaluate_llm_faithfulness.py` | 🟡 | ★★★ |
| 5 | Análise de incerteza completa do IPV (normalização, agregação, imputação) + índices de Sobol | `priority_index.py` | 🟡 | ★★★ |
| 6 | Validação preditiva do IPV com a série histórica do PNI | novo script | 🟡 | ★★★ |
| 7 | Denominadores por público-alvo (idade) no ritmo vacinal e no E2SFCA | `priority_index.py`, `census_e2sfca.py` | 🟡 | ★★ |
| 8 | Competição entre UBS (3SFCA ou BFCA) e capacidade real da oferta | `census_e2sfca.py` | 🟡 | ★★ |
| 9 | MCLP com candidatos viáveis e objetivo de equidade | `location_allocation.py` | 🟡 | ★★ |
| 10 | Pares "desvio positivo" no benchmark kNN | `similarity.py` | 🟢 | ★★ |
| 11 | Tempo real de deslocamento (r5r) e validação contra o AOP/IPEA | E2SFCA + MCLP | 🔴 | ★★★ |
| 12 | Avaliação humana dos planos por gestores | — | 🔴 | ★★ |

---

## 1. IPV — `src/priority_index.py`

**Hoje:** 4 pilares com sub-indicadores convertidos em percentis (alguns dentro da faixa de porte), agregação linear com pesos 25/30/25/20, `NaN → 50` e análise de sensibilidade só dos **pesos dos pilares** (Dirichlet local, Dirichlet uniforme, leave-one-out).

**O que a literatura acrescenta**

- **Incerteza além dos pesos** — Saisana, Saltelli & Tarantola (2005) [#40] e o Handbook OCDE/JRC [#24] tratam como fontes de incerteza *todas* as escolhas do índice: normalização (percentil × min-max × z-score), agregação (linear × geométrica, que reduz a compensação entre pilares), imputação e pesos internos. Hoje os pesos internos (0,55/0,30/0,15; 0,35/0,25/…) e o `NaN → 50` ficam fixos.
  → **Melhoria:** sortear também essas escolhas no Monte Carlo e calcular **índices de sensibilidade de Sobol** (primeira ordem e total) da posição no ranking, dizendo *qual decisão* mais move o Top 20. É exatamente o protocolo de Saisana et al.
- **Imputação silenciosa** — `_pct_rank(...).fillna(50.0)` coloca municípios sem dado no meio da distribuição. → Registrar quantos indicadores foram imputados por município e mostrar isso junto do IPV; incluir a imputação como fator de incerteza.
- **Checagem multivariada (passo 4 do Handbook)** — não há verificação de redundância. IDHM 2010 e alfabetização 2022 tendem a ser fortemente correlacionados, o que dá peso duplo à mesma dimensão. → Matriz de correlação/PCA e alfa de Cronbach por pilar, reportados no artigo.
- **Taxas instáveis em municípios pequenos** — SRAG, dengue, meningite e TB por 100 mil habitantes em municípios com ~1 mil moradores (ex.: Borá) oscilam muito com 1 ou 2 casos, e o percentil amplifica isso. → **Suavização Bayesiana Empírica** (global ou espacial) das taxas antes do ranking — ver Assunção & Reis (1999) **(nova)**, a mesma técnica do item LISA abaixo.
- **Febre amarela binária** — vale 0 ou 100 com peso 0,10, ou seja, ±10 pontos no pilar por um único evento. Considerar contagem suavizada ou peso menor, e testar no Monte Carlo.
- **Denominador errado para ritmo vacinal** — `doses_por_1000_hab` usa a população total; o PNI mede cobertura sobre o **público-alvo** (ex.: < 1 ano, 60+). O projeto já tem a pirâmide etária (`enrich_ibge_age.py`). → Usar doses do grupo ÷ população do grupo. Mohammadi et al. (2021) [#12] fazem o mesmo ajuste por idade no E2SFCA.
- **Validade externa** — Ruela et al. (2025) [#35] mostram associação entre estrutura da UBS e cobertura adequada: dá para usar como validade de construto do pilar Infraestrutura. A validação forte é **preditiva**: o IPV calculado com dados de 2020–2022 antecipa quais municípios perderam cobertura em 2023–2026? A série histórica do PNI (`build_pni_history.py`) já permite isso.

## 2. Acessibilidade — `src/census_e2sfca.py`

**Hoje:** E2SFCA (Luo & Qi 2009 [#11]) por setor censitário, distância euclidiana do ponto interno do setor até a UBS, bandas 1/2/3 km (1,00/0,68/0,22), oferta `S_j = 1` por UBS, variantes SUS-dependente e por doses; só UBS e setores **do próprio município**.

**O que a literatura acrescenta**

- **Efeito de borda** — Gao et al. (2017, *IJHG*, DOI 10.1186/s12942-017-0119-3) **(nova)** mostram que ignorar oferta e demanda além do limite do estudo distorce o índice perto da fronteira. Na Capital, moradores da divisa com Guarulhos, Osasco, Taboão da Serra etc. aparecem sem acesso a UBS que estão a 500 m do outro lado. → **Incluir UBS e setores num buffer de `d0` (3 km) fora do limite** e calcular o índice só para os setores internos. O `.gpkg` já tem os 103 mil setores de SP e o CNES já tem todas as UBS: a mudança é pequena.
- **Superestimação da demanda** — no 2SFCA/E2SFCA um setor coberto por várias UBS é contado como demanda inteira em cada uma. Wan, Zou & Sternberg (2012, *IJGIS* 26: 1073–1089) **(nova)** propõem o **3SFCA**, com pesos de escolha entre UBS concorrentes; Pereira et al. (2021) [#13] usam o **BFCA** (*balanced*), que resolve o mesmo problema e já foi aplicado no Brasil. Uma avaliação em Michigan (PMC6399985) achou o 3SFCA entre as medidas que melhor previam a utilização real.
- **Oferta sem capacidade** — `S_j = 1` trata uma UBS pequena igual a uma grande. → Usar como `S_j` o número de salas de vacina, as horas de funcionamento (turno estendido), equipes ou a capacidade de doses do CNES/PNI. Ruela et al. (2025) [#35] reforçam que a estrutura da UBS importa.
- **Demanda por público-alvo** — mesma questão do IPV: pesar a demanda do setor pela população do grupo-alvo (Mohammadi et al. 2021 [#12], E2SFCA ajustado por idade).
- **Distância euclidiana** — limitação já declarada. → `r5r` [#36] calcula a matriz de tempo de viagem a pé e de transporte público; o projeto AOP/IPEA já publica acesso à saúde em São Paulo (`aopdata`), o que permite **validar** o E2SFCA contra um índice independente.
- **Escolha das bandas e do raio** — 1/2/3 km é uma escolha, não um dado. → Rodar a sensibilidade de `d0` e da curva de decaimento (gaussiana contínua). Isso também responde ao UGCoP de Kwan (2012) **(nova)**: o contexto real de cada morador é incerto, então o resultado deve mostrar quanto muda com o raio. O r2SFCA (Wang & Liu, 2026) calibra o decaimento com fluxos reais, mas exige dados de onde o vacinado mora — fica como trabalho futuro.

## 3. Localização de salas de vacina — `src/location_allocation.py`

**Hoje:** MCLP (Church & ReVelle 1974 [#33]) exato via HiGHS e guloso com gap de otimalidade; candidatos em grade regular de 500 m; demanda = população SUS-dependente dos setores descobertos; cobertura binária euclidiana. A comparação exato × guloso é um ponto forte.

**O que a literatura acrescenta**

- **Candidatos inviáveis** — a grade pode cair em parques, represas e áreas sem imóveis. Estudos de vacinação usam **locais reais**: farmácias e lojas de rede (Bravo, Hu & Long, UCLA), instalações existentes (Bertsimas et al. [#39]). → Filtrar a grade por setores urbanos habitados, ou usar como candidatos escolas, CEUs, farmácias e equipamentos públicos.
- **Equidade** — Chen, Tao & Downs (2022) [#37] reservam até 30% das doses para comunidades vulneráveis e mantêm boa cobertura geral. → Pesar a demanda por vulnerabilidade (renda do setor, SUS-dependência, IPV do distrito) ou usar um objetivo biobjetivo cobertura × equidade.
- **Capacidade e cobertura gradual** — uma sala nova não atende população ilimitada; e cobertura binária é inconsistente com o E2SFCA em bandas. → MCLP capacitado ou cobertura gradual com os mesmos pesos 1,00/0,68/0,22.
- **Comparar com p-mediana** — minimizar a distância média (Bravo et al.) costuma escolher locais diferentes do MCLP; mostrar os dois deixa a recomendação mais robusta.
- **Argumento para o artigo de LLM** — o GeoAnalystBench [#48] relata que seleção ótima de locais está entre as tarefas mais difíceis para LLMs: justifica manter a otimização determinística e deixar o LLM só explicar o resultado.

## 4. Estatística espacial — `src/spatial_stats.py`

**Hoje:** Moran global e LISA (Anselin 1995 [#20]) com matriz Queen padronizada, ilhas ligadas ao vizinho mais próximo, permutação condicional com 999 sorteios e FDR [#21]. A implementação está correta e bem documentada.

**O que a literatura acrescenta**

- **Taxas com populações muito diferentes** — o LISA é aplicado a SRAG/100k e dengue/100k nos 645 municípios. Assunção & Reis (1999, *Stat. Med.* 18: 2147–2162) **(nova)** mostram que, com populações heterogêneas, o Moran comum sobre taxas tem erro tipo I distorcido, e propõem o **Moran com Bayes Empírico (EB Moran)**. Os municípios pequenos de SP são exatamente o caso. → Implementar a taxa EB e o EB Moran (a fórmula é curta; o `esda` do PySAL [#23] também tem).
- **Resolução do p-valor com FDR** — com 999 permutações o menor p possível é 0,002; depois do ajuste BH para 645 testes, poucos municípios conseguem ficar abaixo de 0,05. → Usar 9.999 permutações quando o FDR estiver ligado.
- **Sensibilidade da matriz de vizinhança** — reportar também kNN (k = 5 ou 6) ou banda de distância; se os clusters se mantêm, o resultado é robusto.
- **LISA bivariado** — o estudo da região Norte [#3] usa Moran bivariado entre cobertura e indicadores socioeconômicos. → Ex.: IPV × SUS-dependência, ou ritmo vacinal × IDHM do vizinho.

## 5. Benchmark kNN — `src/similarity.py`

**Hoje:** 5 vizinhos mais próximos por distância euclidiana em variáveis padronizadas de contexto (população, densidade, PIB, IDHM, gastos, estrutura etária).

**O que a literatura acrescenta**

- **Desvio positivo** — Marsh et al. (2004, *BMJ* 329: 1177–9) **(nova)**: aprender com quem tem resultado melhor *nas mesmas condições*. Hoje os pares são parecidos no contexto, mas podem estar tão mal quanto o município-alvo — e o Gemini recebe esses pares como referência. → Entre os ~20 mais parecidos no contexto, escolher os 5 com **melhor ritmo vacinal / menor IPV**. A recomendação do LLM passa a ser "o que municípios iguais a você fazem de diferente".
- **Distância** — com variáveis correlacionadas (PIB, IDHM, alfabetização), a distância de Mahalanobis evita contar a mesma dimensão várias vezes.

## 6. LLM e auditoria — `src/llm_advisor.py`, `src/llm_faithfulness.py`

**Hoje:** Gemini com saída estruturada (Pydantic), temperatura 0,3, modelo padrão `gemini-2.5-flash`; auditoria de cada número do plano (exato / derivado / não verificado), com modelo nulo para a taxa de acerto ao acaso e fidelidade ajustada tipo kappa. O modelo nulo é uma contribuição original — não aparece nos trabalhos de data-to-text revisados.

**O que a literatura acrescenta**

- **Omissão, não só alucinação** — a taxonomia de segurança clínica da *npj Digital Medicine* [#44] separa alucinação de **omissão**. O app já gera `build_deterministic_alerts()`. → Medir **quantos alertas determinísticos e qual `principal_gargalo` do IPV aparecem no plano**. Um plano 100% fiel que ignora o principal problema do município é um plano ruim.
- **Fidelidade ao contexto × correção factual** — Perez (2026) [#47] separa as duas. → Rodar a **ablação sem payload** (só o nome do município): quanto o modelo inventa quando não recebe dados? GeoLLM [#46] já mostrou que o LLM sozinho erra indicadores; medir isso no seu caso prova o valor do grounding.
- **Comparação entre modelos** — Perez avalia 16 configurações de modelos abertos (Qwen, Gemma, Llama). → Repetir a amostra estratificada com 2–3 modelos abertos (via Ollama) além do Gemini; o script já aceita `--model`.
- **Variabilidade e reprodutibilidade** — `gemini-2.5-flash` é um alias que muda com o tempo. → Fixar a versão exata, registrar data e parâmetros, e gerar **3–5 planos por município** para medir a variância da fidelidade.
- **Afirmações não numéricas** — "acima da mediana estadual", "o pior da região" não têm número e escapam da auditoria. O T2R-bench [#42] transforma afirmações em perguntas de verificação. → Checar por regra as comparações direcionais (acima/abaixo, maior/menor) contra o payload.
- **Avaliação humana** — gestores de saúde (ou o grupo de Rocha/Vissoci) pontuando utilidade e viabilidade das ações numa amostra pequena dá a validade que métricas automáticas não dão.

---

## Novas referências citadas aqui

| Referência | Uso |
|---|---|
| ASSUNÇÃO, R. M.; REIS, E. A. A new proposal to adjust Moran's I for population density. *Statistics in Medicine*, v. 18, n. 16, p. 2147–2162, 1999. | EB Moran e taxas suavizadas (IPV e LISA) |
| WAN, N.; ZOU, B.; STERNBERG, T. A three-step floating catchment area method for analyzing spatial access to health services. *International Journal of Geographical Information Science*, v. 26, p. 1073–1089, 2012. | 3SFCA — competição entre UBS |
| GAO, F. et al. Edge effect em medidas de acessibilidade (2SFCA), Nord, França. *International Journal of Health Geographics*, 2017. DOI: 10.1186/s12942-017-0119-3 | Efeito de borda no E2SFCA |
| MARSH, D. R.; SCHROEDER, D. G.; DEARDEN, K. A.; STERNIN, J.; STERNIN, M. The power of positive deviance. *BMJ*, v. 329, p. 1177–1179, 2004. | Pares por desvio positivo no kNN |
| KWAN, M.-P. The uncertain geographic context problem. *Annals of the Association of American Geographers*, 2012. | UGCoP — sensibilidade do raio/bandas |
| Using floating catchment area (FCA) metrics to predict health care utilization patterns, 2019. [PMC6399985](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6399985/) | Comparação empírica 2SFCA × 3SFCA × M2SFCA |
