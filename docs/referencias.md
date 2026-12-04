# Referências Bibliográficas — VacinaSP AI

Referências organizadas por eixo do projeto, com a ligação de cada uma ao módulo que ela fundamenta.

> **Legenda:** ✅ metadados conferidos em busca web (dez/2026) · 📚 clássico da literatura (conferir DOI/páginas antes de citar formalmente)

---

## 1. Contexto: Cobertura vacinal no Brasil e o PNI

| # | Referência | Uso no projeto |
|---|---|---|
| 1 ✅ | DOMINGUES, C. M. A. S.; MARANHÃO, A. G. K.; TEIXEIRA, A. M.; FANTINATO, F. F. S.; DOMINGUES, R. A. S. 46 anos do Programa Nacional de Imunizações: uma história repleta de conquistas e desafios a serem superados. *Cadernos de Saúde Pública*, v. 36, supl. 2, e00222919, 2020. DOI: [10.1590/0102-311x00222919](https://doi.org/10.1590/0102-311x00222919) | Introdução / justificativa (dados PNI) |
| 2 ✅ | ARROYO, L. H.; RAMOS, A. C. V.; YAMAMURA, M. et al. Áreas com queda da cobertura vacinal para BCG, poliomielite e tríplice viral no Brasil (2006-2016): mapas da heterogeneidade regional. *Cadernos de Saúde Pública*, v. 36, n. 4, e00015619, 2020. DOI: [10.1590/0102-311X00015619](https://doi.org/10.1590/0102-311X00015619) | Heterogeneidade municipal; justifica análise por município |
| 3 ✅ | Cobertura vacinal infantil e desigualdades socioeconômicas na região Norte do Brasil. *Revista Brasileira de Epidemiologia* (Moran global, bivariado e LISA; 2018 vs 2022). [SciELO](https://www.scielo.br/j/rbepid/a/K7X3YKKy64rZQ56nJBKq9pz/?lang=pt) | Precedente metodológico direto para `spatial_stats.py` + variáveis socioeconômicas |
| 4 ✅ | Cobertura vacinal em menores de um ano em Minas Gerais — estudo ecológico nos 853 municípios com estatística de varredura. *Revista Brasileira de Enfermagem*. [SciELO](https://www.scielo.br/j/reben/a/PdLx8HFDjkVfB6DQwvP36bh/?lang=en) | Estudo estadual análogo ao recorte SP-645 |
| 5 📚 | SATO, A. P. S. Qual a importância da hesitação vacinal na queda das coberturas vacinais no Brasil? *Revista de Saúde Pública*, v. 52, p. 96, 2018. DOI: 10.11606/S1518-8787.2018052001199 | Fatores além do acesso físico (limitação do IPV) |
| 6 📚 | MACDONALD, N. E.; SAGE Working Group on Vaccine Hesitancy. Vaccine hesitancy: definition, scope and determinants. *Vaccine*, v. 33, n. 34, p. 4161–4164, 2015. DOI: 10.1016/j.vaccine.2015.04.036 | Modelo "3Cs" (confiança, complacência, conveniência) — o projeto atua em *conveniência* |

## 2. Acessibilidade espacial a serviços de saúde (2SFCA / E2SFCA)

| # | Referência | Uso no projeto |
|---|---|---|
| 7 📚 | PENCHANSKY, R.; THOMAS, J. W. The concept of access: definition and relationship to consumer satisfaction. *Medical Care*, v. 19, n. 2, p. 127–140, 1981. | Base conceitual de "acesso" |
| 8 📚 | GUAGLIARDO, M. F. Spatial accessibility of primary care: concepts, methods and challenges. *International Journal of Health Geographics*, v. 3, art. 3, 2004. DOI: 10.1186/1476-072X-3-3 | Revisão de métodos (razão hab./UBS vs. modelos gravitacionais) |
| 9 📚 | RADKE, J.; MU, L. Spatial decompositions, modeling and mapping service regions to predict access to social programs. *Geographic Information Sciences*, v. 6, n. 2, p. 105–112, 2000. | Origem do 2SFCA |
| 10 📚 | LUO, W.; WANG, F. Measures of spatial accessibility to health care in a GIS environment: synthesis and a case study in the Chicago region. *Environment and Planning B*, v. 30, n. 6, p. 865–884, 2003. DOI: 10.1068/b29120 | Formalização do 2SFCA |
| 11 ✅📚 | LUO, W.; QI, Y. An enhanced two-step floating catchment area (E2SFCA) method for measuring spatial accessibility to primary care physicians. *Health & Place*, v. 15, n. 4, p. 1100–1107, 2009. DOI: 10.1016/j.healthplace.2009.06.002 | **Método implementado** em `census_e2sfca.py` (pesos 1,00/0,68/0,22) |
| 12 ✅ | MOHAMMADI, A.; MOLLALO, A.; BERGQUIST, R.; KIANI, B. Measuring COVID-19 vaccination coverage: an enhanced age-adjusted two-step floating catchment area model. *Infectious Diseases of Poverty*, v. 10, art. 118, 2021. DOI: [10.1186/s40249-021-00904-6](https://doi.org/10.1186/s40249-021-00904-6) | **Aplicação de E2SFCA + Moran a postos de vacinação** — referência-chave |
| 13 ✅📚 | PEREIRA, R. H. M. et al. Geographic access to COVID-19 healthcare in Brazil using a balanced float catchment area approach. *Social Science & Medicine*, 2021 (versão IPEA). [IPEA](https://repositorio.ipea.gov.br/server/api/core/bitstreams/3af7784c-3a64-4725-b8db-3718831bf3e4/content) | Variante BFCA no Brasil; comparação com E2SFCA |
| 14 ✅ | Acesso potencial à Atenção Primária via 2SFCA em município de Minas Gerais. *REFACS* (UFTM), 2024. [PDF](https://seer.uftm.edu.br/revistaeletronica/index.php/refacs/article/download/7747/7490/43046) | Aplicação brasileira com UBS |
| 15 📚 | WANG, F. Measurement, optimization, and impact of health care accessibility: a methodological review. *Annals of the Association of American Geographers*, v. 102, n. 5, p. 1104–1112, 2012. | Revisão geral |

## 3. Geometria computacional: Voronoi e áreas de abrangência

| # | Referência | Uso no projeto |
|---|---|---|
| 16 📚 | OKABE, A.; BOOTS, B.; SUGIHARA, K.; CHIU, S. N. *Spatial Tessellations: Concepts and Applications of Voronoi Diagrams*. 2. ed. Chichester: Wiley, 2000. | Referência canônica de Voronoi (`geo_analysis.py`) |
| 17 📚 | DE BERG, M.; CHEONG, O.; VAN KREVELD, M.; OVERMARS, M. *Computational Geometry: Algorithms and Applications*. 3. ed. Springer, 2008. | Voronoi e Convex Hull (algoritmos) |
| 18 ✅ | ROCHA, T. A. H.; BOITRAGO, G. M.; MÔNICA, R. B. et al. National COVID-19 vaccination plan: using artificial spatial intelligence to overcome challenges in Brazil. *Ciência & Saúde Coletiva*, v. 26, n. 5, p. 1885–1898, 2021. DOI: [10.1590/1413-81232021265.02312021](https://doi.org/10.1590/1413-81232021265.02312021) | **Áreas de abrangência das ~32 mil UBS com sala de vacina** — trabalho brasileiro mais próximo |

## 3b. Otimização de localização

| # | Referência | Uso no projeto |
|---|---|---|
| 33 📚 | CHURCH, R.; REVELLE, C. The maximal covering location problem. *Papers of the Regional Science Association*, v. 32, n. 1, p. 101–118, 1974. DOI: 10.1007/BF01942293 | **Modelo MCLP implementado** em `location_allocation.py` (onde abrir novas salas / estender horário) |
| 34 📚 | HUANGFU, Q.; HALL, J. A. J. Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, v. 10, p. 119–142, 2018. DOI: 10.1007/s12532-017-0130-5 | Solver MILP usado via `scipy.optimize.milp` |

## 4. Estatística espacial (Moran, LISA, FDR, MAUP)

| # | Referência | Uso no projeto |
|---|---|---|
| 19 📚 | MORAN, P. A. P. Notes on continuous stochastic phenomena. *Biometrika*, v. 37, n. 1/2, p. 17–23, 1950. | Moran's I global |
| 20 📚 | ANSELIN, L. Local Indicators of Spatial Association — LISA. *Geographical Analysis*, v. 27, n. 2, p. 93–115, 1995. DOI: 10.1111/j.1538-4632.1995.tb00338.x | **LISA implementado** em `spatial_stats.py` |
| 21 📚 | BENJAMINI, Y.; HOCHBERG, Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society B*, v. 57, n. 1, p. 289–300, 1995. | Correção FDR dos clusters LISA |
| 22 📚 | OPENSHAW, S. *The Modifiable Areal Unit Problem*. CATMOG 38. Norwich: Geo Books, 1984. | Efeito MAUP (ρ = −0,768 distrito × E2SFCA) |
| 23 📚 | REY, S. J.; ANSELIN, L. PySAL: a Python library of spatial analytical methods. *Review of Regional Studies*, v. 37, n. 1, p. 5–27, 2007. | Software (se `esda`/`libpysal` forem usados) |

## 5. Índice composto (IPV) e similaridade (kNN)

| # | Referência | Uso no projeto |
|---|---|---|
| 24 📚 | OECD; JRC. *Handbook on Constructing Composite Indicators: Methodology and User Guide*. Paris: OECD Publishing, 2008. | Normalização, ponderação e agregação do IPV (`priority_index.py`) |
| 25 📚 | COVER, T.; HART, P. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, v. 13, n. 1, p. 21–27, 1967. | kNN (`similarity.py`) |
| 26 📚 | PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011. | Software |

## 6. IA Generativa / LLMs em saúde pública

| # | Referência | Uso no projeto |
|---|---|---|
| 27 ✅ | Evaluating Large Language Models for Public Health Classification and Extraction Tasks (equipe UKHSA). arXiv:2405.14766, 2024. [arXiv](https://arxiv.org/abs/2405.14766) | Avaliação de LLMs em tarefas de saúde pública |
| 28 ✅ | A Risk Taxonomy and Reflection Tool for Large Language Model Adoption in Public Health. arXiv:2411.02594, 2024. [arXiv](https://arxiv.org/abs/2411.02594) | Riscos/governança — justifica saída estruturada + alertas determinísticos |
| 29 ✅ | Do ChatGPT and Other Artificial Intelligence Bots Have Applications in Health Policy-Making? Opportunities and Threats. [PMC10843407](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10843407/) | LLMs em formulação de políticas |
| 30 ✅ | EpiWorld: Grounding LLM Policy Agents in Epidemiological World Models. arXiv:2610.02744, 2026. [arXiv](https://arxiv.org/abs/2610.02744) | LLM como camada de apoio à decisão com supervisão humana (*preprint*) |
| 31 📚 | SINGHAL, K. et al. Large language models encode clinical knowledge. *Nature*, v. 620, p. 172–180, 2023. | Capacidade/limites de LLMs em saúde |
| 32 📚 | THIRUNAVUKARASU, A. J. et al. Large language models in medicine. *Nature Medicine*, v. 29, p. 1930–1940, 2023. | Revisão |

---

## Lacunas observadas (oportunidade de contribuição)

- Não foi encontrado estudo brasileiro que aplique **E2SFCA especificamente a salas de vacina/UBS** em escala de setor censitário — o recorte da Capital SP é uma contribuição original.
- A literatura sobre LLMs em saúde pública é majoritariamente de *preprints* e foca em extração/classificação; **geração de planos de ação municipais a partir de dados auditáveis** é pouco explorada.
