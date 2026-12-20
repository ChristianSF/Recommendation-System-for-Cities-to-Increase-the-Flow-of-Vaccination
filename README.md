# VacinaSP AI — Sistema de Recomendação para Expansão do Fluxo de Vacinação

Aplicação interativa em **Streamlit** que combina **geoprocessamento métrico (SIRGAS 2000)**, **dados públicos oficiais atualizados (IBGE, CNES, PNI, SICONFI e Vigilância Epidemiológica)**, **similaridade multidimensional via Machine Learning (`scikit-learn`)** e **IA Generativa estruturada (Google Gemini API + Pydantic)** para apoiar gestores públicos na expansão do fluxo de vacinação e contenção de doenças imunopreveníveis nos **645 municípios do Estado de São Paulo**.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChristianSF/Recommendation-System-for-Cities-to-Increase-the-Flow-of-Vaccination/blob/main/notebooks/VacinaSP_AI_visualizacao.ipynb)

> 📓 **Quer ver tudo em gráficos?** O notebook [`notebooks/VacinaSP_AI_visualizacao.ipynb`](notebooks/VacinaSP_AI_visualizacao.ipynb) reúne todas as análises (IPV, robustez, LISA, ANS, Voronoi, E2SFCA/MAUP, MCLP e auditoria do Gemini) em mapas e gráficos estáticos, e roda direto no Colab.

> **Origem do projeto:** o VacinaSP AI começou como projeto final da disciplina de **Inteligência Artificial** da **Universidade Federal de São Paulo (UNIFESP)**, ministrada na época pelo **Prof. Fabio Faria**, e foi ampliado depois para a versão atual.

---

## Principais Funcionalidades

1. **Página Inicial Didática & Metodologia Visual**
   - Apresenta de forma acessível (inclusive com diagrama interativo ilustrativo) o que são e para que servem o **Diagrama de Voronoi**, o **Fecho Convexo (Convex Hull)** e o **Índice de Prioridade Vacinal (IPV 0–100)**, guiando o usuário diretamente aos mapas estadual e municipal.

2. **Panorama Estadual de São Paulo (645 Municípios) & Índice de Prioridade Vacinal (IPV 0–100)**
   - **Mapa coroplético interativo de todo o Estado de SP** com seletor de métrica (IPV, Ritmo PNI, Hab./UBS, Saúde/hab., Educação/hab., SRAG/100k, Dengue/100k e IDHM) e filtro por **faixa populacional** (`<20k`, `20k–50k`, `50k–100k`, `>100k`).
   - **Score prescritivo IPV (0–100)** ([`src/priority_index.py`](src/priority_index.py)) combinando 4 pilares ponderados — **Infraestrutura/UBS (25%)**, **Fluxo Vacinal & Evasão (30%)**, **Risco Epidemiológico (25%)** e **Contexto Sociofiscal (20%)** — com normalização por porte populacional para evitar distorções de microcidades (efeito piso do FPM em Borá) vs. metrópoles.
   - **Matriz de correlações (Spearman)** e **Top 20 municípios prioritários para investimento** com atalho direto para o mapa municipal.
   - **Análise de Sensibilidade dos Pesos do IPV** (`ipv_weight_sensitivity()` — OECD/JRC, 2008): Monte Carlo com pesos sorteados por Dirichlet, cenário de pesos 100% aleatórios, pesos iguais e *leave-one-out* por pilar, exibindo a probabilidade de cada município permanecer no Top 20 (detalhes em [Robustez do IPV](#robustez-do-ipv-análise-de-sensibilidade-dos-pesos)).

3. **Geoprocessamento Métrico (SIRGAS 2000 / EPSG:31983) & Vacinas por Posto (UBS)**
   - Mapa interativo em **Folium** com contorno oficial do município (IBGE), **Diagrama de Voronoi recortado exatamente ao limite municipal** (colorido por área de abrangência em km² para destacar vazios assistenciais), **Fecho Convexo (Convex Hull)** e marcadores das **5.293 UBS/Postos SUS ativos** diferenciando **turno noturno / 24h**.
   - **Detalhamento por UBS (PNI × CNES)**: cada posto exibe no popup do mapa e em gráficos dedicados o volume mensal de doses aplicadas e a quantidade exata de cada tipo de vacina aplicada naquela unidade.

4. **Eficiência Fiscal, Perfil Socioeconômico & 15 Doenças Imunopreveníveis**
   - Integra **IDHM (PNUD/2010)**, **Alfabetização (IBGE Censo 2022)**, **PIB per capita (IBGE 2023)** e **Investimento Municipal em Saúde, Atenção Básica (10.301) e Educação (SICONFI DCA 2025/2024)** em um **Gráfico de Quadrantes de Eficiência**.
   - Painel completo cruzando **15 doenças imunopreveníveis** (*Influenza, COVID-19, VSR, Dengue, Febre Amarela [humanos + epizootias], Doença Meningocócica, Meningite não meningocócica, Tuberculose/BCG, Hepatite B, Sarampo, Rubéola, Difteria, Tétano Acidental, Tétano Neonatal e Raiva Humana*) com as doses das vacinas correspondentes no PNI.

5. **Benchmark Multidimensional (`scikit-learn`) & Consultor Google Gemini AI**
   - Encontra os **5 municípios mais similares** via kNN multidimensional e envia todos os indicadores reais + IPV em JSON auditável para a **Google Gemini API** (`google-genai` + `Pydantic`), gerando um **Plano de Ação Municipal priorizado** exportável em Markdown (`.md`).

---

## Exemplo: Fecho Convexo e Diagrama de Voronoi na Capital

![Fecho Convexo e Diagrama de Voronoi das UBS SUS no município de São Paulo](docs/img/sp_capital_fecho_convexo_voronoi.png)

- **(A) Fecho Convexo (Convex Hull)**: o menor polígono convexo que envolve todas as UBS, recortado ao limite municipal. A área do município fora dele indica regiões **sem nenhuma UBS no entorno**. Na Capital, as 492 UBS SUS cobrem 81,8% dos 1.524 km², e a maior parte da área descoberta fica no extremo sul (Parelheiros e Marsilac) e no extremo norte.
- **(B) Diagrama de Voronoi**: divide o território em células, uma por UBS, com todos os pontos mais próximos daquela unidade do que de qualquer outra. A célula representa a **área de influência** do posto. Células grandes (vermelho escuro) indicam **vazios assistenciais**, onde o morador fica longe da UBS mais próxima; células pequenas (amarelo) indicam rede densa. A média é de 3,1 km² por célula, mas a maior chega a 81 km².

Os cálculos usam o mesmo motor do app ([`src/geo_analysis.py`](src/geo_analysis.py)), em coordenadas métricas SIRGAS 2000 / UTM 23S (EPSG:31983), para que áreas e distâncias saiam em km² e km reais. Para regenerar a figura: `python scripts/paper/make_readme_figures.py`.

---

## Fontes de Dados Oficiais (Pipeline ETL)

| Domínio | Fonte Oficial | Referência |
|---|---|---|
| Demografia & Território | IBGE API (`4714`, `6579`, `5938`, Malha v3) | Censo 2022, Est. 2026, PIB 2023 |
| Educação & Desenvolvimento | IBGE (`9543`) + PNUD/IPEA | Alfabetização 2022 + IDHM 2010 |
| Finanças Públicas (Saúde e Educação) | Tesouro Nacional — SICONFI (`DCA Anexo I-E`) | Exercício 2025 (fallback 2024) |
| Infraestrutura de Saúde (UBS/Postos) | Ministério da Saúde — CNES (OpenDataSUS S3) | Novembro/2026 |
| Fluxo Vacinal e Vacinas por Posto | Ministério da Saúde — PNI (OpenDataSUS S3) | Série Histórica 2020–2026 (28 trimestres em Parquet) + Out/2026 |
| Saúde Suplementar (Pop. SUS-Dependente) | ANS — Dados Abertos (`pda-024-icb-SP`) | Setembro/2026 (planos médico-hospitalares) |
| Setores Censitários & E2SFCA | IBGE Censo 2022 (`SP_setores_CD2022.gpkg`) | 103.620 setores SP (27.301 na Capital) |
| 15 Doenças Imunopreveníveis | SIVEP-Gripe (SRAG), SINAN (Dengue), MS (Febre Amarela), RIPSA | 2024–2026 |

---

## Estrutura do Projeto

```text
.
├── app.py                        # Ponto de entrada Streamlit: configuração, barra lateral e roteamento das 5 páginas
├── ROADMAP.md                    # Frentes do projeto, estado de cada uma e próximos passos
├── scripts/
│   ├── etl/                         # Pipeline de dados que alimenta o app
│   │   ├── update_data.py           # ETL principal: IBGE + Malha GeoJSON + CNES + PNI (streaming)
│   │   ├── enrich_data.py           # Enriquecimento: IDHM + Alfabetização + SICONFI + 15 Doenças + Vacinas por UBS
│   │   ├── enrich_ans.py            # Saúde Suplementar (ANS) e População Exclusivamente SUS-Dependente
│   │   ├── enrich_ibge_age.py       # Pirâmide Etária IBGE Censo 2022 (Tabela 9514) e ritmo vacinal por faixa etária
│   │   └── build_pni_history.py     # ETL histórico particionado do PNI (2020–2026, 28 trimestres em Parquet)
│   ├── capital/                     # Análises intra-municipais da Capital SP
│   │   ├── build_capital_districts.py          # 96 Distritos da Capital SP (IBGE 9923 + GeoSampa WFS)
│   │   ├── build_capital_census_e2sfca.py      # Setores Censitários IBGE 2022 + Voronoi Populacional + E2SFCA (Luo & Qi 2009)
│   │   └── build_capital_location_allocation.py # Demanda por setor censitário + cenários MCLP da Capital
│   └── paper/                       # Experimentos e figuras do artigo
│       ├── evaluate_llm_faithfulness.py # Avaliação em lote da fidelidade do Gemini (amostra estratificada por porte)
│       └── make_readme_figures.py   # Gera a figura do README (Fecho Convexo + Voronoi na Capital SP)
├── src/
│   ├── config.py                    # Caminhos, CRS métrico (EPSG:31983), benchmarks MS e config Gemini
│   ├── data_loader.py               # Loaders com cache (@st.cache_data)
│   ├── priority_index.py            # IPV (0–100) em 4 pilares normalizados por porte + análise de sensibilidade dos pesos (Monte Carlo)
│   ├── geo_analysis.py              # Motor geoespacial (Convex Hull real em km², Voronoi recortado)
│   ├── spatial_stats.py             # Autocorrelação Espacial Formal: Moran's I Global + LISA (Anselin 1995) + FDR
│   ├── census_e2sfca.py             # Voronoi ponderado por população e E2SFCA sobre Setores Censitários IBGE 2022
│   ├── similarity.py                # Similaridade multidimensional entre municípios (scikit-learn kNN)
│   ├── llm_advisor.py               # Integração Google Gemini API (structured output Pydantic)
│   ├── llm_faithfulness.py          # Auditoria de fidelidade numérica dos planos gerados pelo Gemini
│   ├── location_allocation.py       # Otimização de localização de salas de vacina (MCLP exato + guloso)
│   ├── ui/                          # Páginas da interface Streamlit (uma por módulo)
│   │   ├── common.py                # Formatação (fmt_*), lista de páginas e navegação
│   │   ├── home.py                  # Início & Metodologia
│   │   ├── state_panorama.py        # Panorama Estadual + sensibilidade dos pesos do IPV
│   │   ├── city_detail.py           # Análise Municipal Detalhada + auditoria do plano Gemini
│   │   ├── ubs_search.py            # Consulta de UBS (catálogo de busca, entorno, histórico)
│   │   └── capital_districts.py     # Capital SP (96 distritos) + otimização MCLP
│   └── visualizations/              # Mapas Folium e gráficos Plotly, por tema
│       ├── state.py                 # Coroplético SP, LISA, Moran, correlações, ANS, incerteza do IPV
│       ├── city.py                  # Mapa municipal (Voronoi/Hull), pares, eficiência, histórico, pirâmide etária
│       ├── ubs.py                   # Carga, vacinas, histórico, entorno e benchmark por UBS
│       └── capital.py               # Distritos, Voronoi populacional e MCLP da Capital
├── notebooks/
│   └── VacinaSP_AI_visualizacao.ipynb # Visualização completa das análises (pronto para o Colab)
├── docs/
│   ├── paper/                    # Material do artigo
│   │   ├── referencias.md        # Referências bibliográficas comentadas por módulo
│   │   ├── referencias.bib       # Mesmas referências em BibTeX (LaTeX/Overleaf)
│   │   └── melhorias_literatura.md # Melhorias sugeridas pela literatura, priorizadas
│   └── img/                      # Figuras do README
├── data/
│   └── processed/                # Bases limpas e unificadas geradas pelo ETL
├── .streamlit/config.toml        # Tema visual moderno
├── .env.example                  # Modelo de variáveis de ambiente (GEMINI_API_KEY)
└── requirements.txt              # Dependências Python modernas
```

---

## Como Executar Localmente

### 1. Instalar dependências
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configurar a chave do Google Gemini (opcional para os mapas/gráficos, necessário para o Plano com IA)
Copie o arquivo `.env.example` para `.env` e informe sua chave (obtida gratuitamente no [Google AI Studio](https://aistudio.google.com/apikey)):
```bash
cp .env.example .env
```
Você também pode informar a chave diretamente pela barra lateral da aplicação.

### 3. Atualizar os dados oficiais (opcional — os dados processados já acompanham o repositório)
```bash
# Pipeline completo estadual (IBGE + CNES + PNI + SICONFI + 15 Doenças + Vacinas por UBS)
python scripts/etl/update_data.py

# Apenas re-executar o enriquecimento socioeconômico, fiscal, epidemiológico e por UBS
python scripts/etl/enrich_data.py

# Atualizar o recorte intra-municipal dos 96 Distritos da Capital SP (IBGE 9923 + GeoSampa WFS)
python scripts/capital/build_capital_districts.py

# Enriquecer população exclusivamente SUS-dependente via Dados Abertos ANS (645 municípios)
python scripts/etl/enrich_ans.py

# Calcular Voronoi Populacional + E2SFCA sobre Setores Censitários IBGE 2022 (Capital ou qualquer código IBGE)
python scripts/capital/build_capital_census_e2sfca.py
# Exemplo para outro município de SP (ex.: Guarulhos 3518800):
python scripts/capital/build_capital_census_e2sfca.py --municipio 3518800

# Histórico particionado do PNI (2020–2026 trimestral em Parquet)
python scripts/etl/build_pni_history.py
```

### 4. Iniciar o dashboard Streamlit
```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Robustez do IPV: Análise de Sensibilidade dos Pesos

Os pesos dos 4 pilares do IPV (25% / 30% / 25% / 20%) são uma escolha normativa. Seguindo os passos de incerteza e sensibilidade do *Handbook on Constructing Composite Indicators* (OECD/JRC, 2008), a função `ipv_weight_sensitivity()` em [`src/priority_index.py`](src/priority_index.py) testa o quanto o ranking depende dessa escolha:

1. **Monte Carlo local**: 2.000 vetores de pesos sorteados de uma Dirichlet centrada nos pesos originais (concentração 20 ⇒ desvio padrão de ±8,7 a ±10,0 p.p. por peso).
2. **Incerteza máxima**: 2.000 vetores de Dirichlet(1, 1, 1, 1), em que qualquer combinação de pesos é igualmente provável.
3. **Cenários determinísticos**: pesos iguais (25% cada) e remoção de um pilar por vez (*leave-one-out*), com renormalização dos demais.

Para cada cenário calculam-se o **Spearman** entre o ranking simulado e o original e a **fração do Top 20 original mantida**; para cada município, a **mediana e o intervalo P5–P95 da posição** e a **probabilidade de permanecer no Top 20**. A análise fica no painel expansível "🎲 Robustez do ranking" da página Panorama Estadual, com controles de número de simulações e intensidade da perturbação.

**Resultados (645 municípios, 2.000 simulações, semente 42):**

| Teste | Spearman vs. original | Top 20 mantido |
|---|---|---|
| Monte Carlo local (média; P5) | 0,946; 0,851 | 77%; 55% |
| Pesos 100% aleatórios (média) | 0,797 | 53% |
| Pesos iguais (25% cada) | 0,989 | 90% |
| Sem Infraestrutura / UBS | 0,912 | 50% |
| Sem Ritmo Vacinal / Evasão | **0,681** | **35%** |
| Sem Risco Epidemiológico | 0,935 | 70% |
| Sem Vulnerabilidade Sociofiscal | 0,925 | 55% |

- O ranking geral é **robusto** à escolha dos pesos, e os pesos adotados são praticamente equivalentes a pesos iguais.
- **7 municípios** têm probabilidade ≥ 90% de permanecer no Top 20 (Serra Azul, Nova Granada, Populina, Potirendaba, Vera Cruz, São Luiz do Paraitinga e Santa Branca) e formam o núcleo de **prioridades robustas**. A partir da ~11ª posição, a ordem depende dos pesos e deve ser lida como **zona de incerteza**.
- O pilar **Ritmo Vacinal / Evasão** é o mais influente: removê-lo é o que mais altera o ranking.

---

## Otimização de Localização: Onde Abrir Novas Salas de Vacina (MCLP)

O diagnóstico (Voronoi, E2SFCA, IPV) mostra **onde faltam** postos; a otimização de localização responde **onde agir** para alcançar mais gente. O módulo [`src/location_allocation.py`](src/location_allocation.py) implementa o **Maximal Covering Location Problem** (Church & ReVelle, 1974) sobre a Capital:

- **Demanda**: os 26.889 setores censitários habitados (IBGE 2022), com a população projetada para 2026 multiplicada pela fração SUS-dependente da ANS (49,5%), ou seja, 5,9 milhões de moradores.
- **Cobertura**: um setor está coberto se há posto a até **R** metros (padrão 1 km, o trecho caminhável do E2SFCA). Setores já cobertos pela rede atual saem do problema.
- **Candidatos**: grade regular de 500 m dentro do município (cenário *novas salas*) ou as UBS sem turno noturno (cenário *turno estendido*).
- **Modelo**: escolher exatamente **p** locais que maximizem a população coberta. Resolvido de forma **exata** por programação linear inteira (`scipy.optimize.milp`, solver HiGHS) e também pela **heurística gulosa**, que gera a curva de retornos decrescentes e permite medir o *gap* de otimalidade.

**Resultados (Capital SP, população SUS-dependente):**

| Cenário | Raio | Cobertura atual | Com intervenção | Moradores alcançados | Guloso vs. ótimo |
|---|---|---|---|---|---|
| 5 novas salas | 1 km | 86,0% | 88,0% | +117.789 | igual |
| 10 novas salas | 1 km | 86,0% | 89,4% | +201.059 | igual |
| 20 novas salas | 1 km | 86,0% | 91,7% | +331.089 | 0,96% abaixo |
| Turno estendido em 10 UBS | 1,5 km | 81,3% | 87,4% | +360.631 | igual |

- As primeiras novas salas caem na região central e centro-sul (Vila Mariana, Consolação, Saúde, Jardim Paulista e Moema), onde a densidade é alta e a análise distrital já apontava distritos sem UBS SUS.
- Estender o horário de 10 UBS existentes (Jardim Brasil, Paraisópolis, Perus, entre outras) alcança mais moradores do que abrir 20 salas novas, com custo muito menor.
- **Limitações**: a distância é em linha reta e a fração SUS-dependente é municipal, aplicada igualmente a todos os setores; em áreas de renda alta a demanda SUS pode estar superestimada.

No app, a aba **"📍 Onde Abrir Novas Salas (MCLP)"** da página da Capital permite escolher o cenário, **p**, o raio e o método, e mostra o mapa, a curva de cobertura e a tabela de locais. Para gerar a base de demanda e os cenários padrão (requer o GPKG de setores do IBGE em `data/raw/`):
```bash
python scripts/capital/build_capital_location_allocation.py
```

---

## Auditoria de Fidelidade Numérica do Gemini

Todo plano gerado pelo Gemini passa por uma auditoria automática ([`src/llm_faithfulness.py`](src/llm_faithfulness.py)), exibida logo abaixo do plano: **cada número que o modelo escreveu existe no JSON que ele recebeu?**

1. **Extração**: todos os números dos campos textuais do plano, em formato pt-BR (`1.351.284`, `70,8`, `R$ 1.234,56`, `24 mil`, `1,35 milhão`, `45%`).
2. **Verificação** contra o payload, respeitando a precisão escrita e o tipo (percentual só casa com campo percentual; R$ só com campo monetário):
   - **Exato**: valor presente no JSON;
   - **Derivado**: diferença, razão ou variação % entre o **mesmo indicador** do município, da mediana SP e das cidades similares, ou contra os parâmetros de hab./UBS do MS;
   - **Não encontrado**: possível alucinação, sinalizada para revisão humana;
   - **Projeção** (metas em *impacto esperado*) e **Ignorado** (anos, unidades, contagens ≤ 10) ficam fora do escore.
3. **Métricas**: fidelidade (%), % de ações cuja justificativa cita um dado verificado, **taxa de acerto ao acaso** (os mesmos números perturbados em ±10–50% e verificados de novo) e **fidelidade ajustada ao acaso**, `(obs − acaso) / (100 − acaso)`, análoga ao kappa de Cohen.

Para avaliar o modelo em lote (amostra estratificada por porte populacional), salvando planos, alegações e resumo em `data/processed/llm_eval/<modelo>/`:
```bash
python scripts/paper/evaluate_llm_faithfulness.py --n 40 --model gemini-2.5-flash
python scripts/paper/evaluate_llm_faithfulness.py --reauditar --model gemini-2.5-flash   # reaudita sem chamar a API
```

---

## Análise Intra-Municipal da Capital (96 Distritos de São Paulo)

No nível **municipal agregado**, a **Capital de São Paulo** (~11,9 milhões de habitantes e 493 UBS SUS) esconde enormes desigualdades internas entre zonas e bairros. Por isso, o projeto inclui uma página dedicada (**🏙️ Capital SP — 96 Distritos**) gerada por [`scripts/capital/build_capital_districts.py`](scripts/capital/build_capital_districts.py):

1. **Polígonos e População Oficial por Distrito**:
   - Cruza os **96 Distritos Administrativos** e **32 Subprefeituras** (malha oficial do **GeoSampa**) com a população residente do **Censo IBGE 2022 (`Tabela 9923 — N10`)**, escalada proporcionalmente para a estimativa IBGE 2026.
2. **Refinamento de Coordenadas via WFS Oficial do GeoSampa**:
   - Corrige automaticamente **191 coordenadas imprecisas do CNES federal** (incluindo postos da Zona Norte que tinham fallback na Praça da Sé) usando a camada oficial `geoportal:equipamento_saude_ubs_posto_centro` da Prefeitura de São Paulo, alocando **492 UBS SUS** com precisão nos 96 distritos.
3. **Carga Real por Posto e Prioridade Distrital (0–100)**:
   - Calcula **habitantes/UBS**, **doses aplicadas/mês (PNI)**, **doses/UBS ativa**, **mix de vacinas por distrito** e um **Score de Prioridade de Investimento Distrital** para identificar distritos sem nenhuma UBS SUS (República, Liberdade e Consolação) e bolsões sobrecarregados (Pinheiros, Santana, Jardim Paulista, Vila Mariana, Perus, Tatuapé, Campo Belo).
4. **Rigor Geoespacial Avançado (Implementado — Nível Publicação)**:
   - **Autocorrelação Espacial Formal (`src/spatial_stats.py`)**: Moran's I Global e clusters locais **LISA** (Anselin, 1995) em SIRGAS 2000 com 999 permutações condicionais e controle **FDR (Benjamini-Hochberg)** nos 645 municípios de SP (conectando explicitamente a ilha de Ilhabela) e nos 96 distritos da Capital.
   - **População Exclusivamente SUS-Dependente (`scripts/etl/enrich_ans.py`)**: Integração dos microdados da **ANS (Set/2026)** filtrando exclusivamente planos médico-hospitalares (18,71 milhões de beneficiários; 40,5% de SP), reduzindo o número de municípios acima de 12.000 hab./UBS de **34 (bruto) para 3 (real SUS-dependente: Carapicuíba, Itaquaquecetuba e Taboão da Serra)**.
   - **Setores Censitários IBGE 2022 + Voronoi Populacional + E2SFCA (`src/census_e2sfca.py`)**: Cruza os **27.301 setores censitários** da Capital com as **492 UBS SUS** em raio flutuante de 3 km (`[1,00; 0,68; 0,22]` — Luo & Qi, 2009), comprovando o **efeito MAUP** (`ρ = -0,768` entre `hab/UBS` distrital e E2SFCA) e identificando células de Voronoi reais com até **120,8 mil moradores** (ex.: UBS Nossa Senhora do Brasil).
