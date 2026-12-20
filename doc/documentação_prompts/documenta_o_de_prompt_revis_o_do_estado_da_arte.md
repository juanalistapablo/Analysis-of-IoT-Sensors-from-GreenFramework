# Documentação de Prompt — Revisão Textual (Estado da Arte)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  💬 REGISTRO DE INTERAÇÃO — REVISÃO GRAMATICAL E ADEQUAÇÃO ACADÊMICA         │
└──────────────────────────────────────────────────────────────────────────────┘

```

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 👤 USUÁRIO (Prompt enviado)                                                  │
└──────────────────────────────────────────────────────────────────────────────┘

```

> Melhore os erros de português desse texto e deixe ele mais adequado para um trabalho acadêmico, mantendo os termos técnicos e o sentido original:
>
> **3 Estado da Arte**
>
> Nesse capítulo, a gente apresenta o estado da arte em detecção de anomalias e falhas em séries temporais de grandezas elétricas usando aprendizado de máquina. A análise, é baseada em uma revisão sistemática da literatura [...]
>
> **3.1 Revisão sistemática da literatura**
>
> A revisão sistemática da literatura (RSL), teve como objetivo ver como o aprendizado de máquina vem sendo usado pra detecção de anomalias em dados de energia elétrica, prestando atenção nos tipos de dados usados, no tratamento da qualidade das medições, nos algoritmos e na avaliação dos resultados sem rótulos confiáveis de falhas. [...]
>
> **3.1.1 Questões de pesquisa e estratégia de busca**
>
> A gente definiu cinco questões de pesquisa (QP), que guiou a busca, a extração e a análise [...] A busca foi feita nas bases IEEE Xplore e Scopus, com última atualização em 3 de novembro de 2026, pegando publicações a partir de 2021. [...]
>
> **3.1.2 Critérios de seleção e extração de dados**
>
> Os critérios de inclusão (IC) e exclusão (EC) da Tabela 3.1, foi aplicado em duas etapas: triagem por título, resumo e palavras-chave, e depois leitura completa dos estudos pré-selecionados. As revisões de literatura que a gente achou serviu só como apoio à fundamentação teórica. [...]
>
> **3.1.3 Visão geral dos estudos selecionados**
>
> O processo de identificação e seleção dos estudos foi documentado seguindo o fluxo PRISMA [...] A busca nas bases retornou 356 registros (331 no Scopus e 25 no IEEE Xplore), sem duplicatas entre as duas bases. Além disso, 6 estudos foi incluído de outras fontes, por busca manual e olhando as referências de trabalhos já selecionados. [...]
>
> **3.1.4 Panorama bibliométrico**
>
> A análise bibliométrica foi feita sobre os registros exportados da base Scopus, porque é a fonte com mais volume e com metadados completos de autoria, afiliação e citações [...] A idade média de pouco mais de dois anos e o crescimento do número de documentos, de 38 em 2021 para 72 em 2024, confirma que se trata de uma literatura recente e crescendo. A produção é liderada pela China, tanto em volume quanto em citações [...] mais a participação brasileira é bem pequena, o que mostra a importância de estudos aplicados à infraestrutura nacional. [...]
>
> **3.1.5 Síntese dos resultados da revisão**
>
> A revisão mostra um campo em crescimento, com muita presença de métodos de aprendizado profundo e com aplicações focadas em redes elétricas, sistemas fotovoltaicos e medidores residenciais. Os estudos primários selecionados mostra avanços consistentes na modelagem de séries temporais elétricas, mais também indica que a maior parte das propostas analisa só uma unidade ou um único sinal agregado [...]
>
> **3.2 Trabalhos relacionados**
>
> A partir dos 17 estudos primários selecionados, a gente discute de forma crítica o estado da arte, organizando a análise segundo as questões de pesquisa definidas na Seção 3.1.1.
>
> **3.2.1 Dados, domínios e grandezas analisadas (QP1)**
>
> Os estudos selecionados cobre um espectro amplo de aplicações. O grupo mais perto desse trabalho analisa o consumo de energia em edificações. [...] Em contexto institucional, Tombal (2026) analisa o monitoramento elétrico de um hospital, com mais de 3,4 milhões de observações e 103 variáveis elétricas [...] o estudo mais próximo, em escala e em diversidade de grandezas, da base da UFMA. [...] Então, dá pra ver que a maior parte dos estudos usa uma grandeza principal (consumo ou potência ativa) ou um conjunto de variáveis de um único ponto de medição. [...]
>
> **3.2.2 Qualidade e preparação dos dados (QP2)**
>
> O tratamento da qualidade dos dados, aparece de forma explícita em poucos estudos. Tombal (2026) dedica uma etapa específica à triagem de qualidade, que diminuiu a base de 3.429.555 para 3.076.297 observações e tirou uma variável constante antes da modelagem [...] No geral, os estudos não fala de falhas de comunicação, lacunas longas ou duplicatas de registro, que são problemas bem comuns em sistemas reais de telemetria, tipo o Green Framework. [...]
>
> **3.2.3 Métodos de detecção (QP3)**
>
> Kain e Raju (2026) compara Isolation Forest (IF), Local Outlier Factor (LOF) e Análise de Componentes Principais (PCA) e mostra que os métodos captura fenômenos diferentes [...] Os autoencoders (AE), formam a família mais frequente no conjunto selecionado. [...] Quanto à forma de modelagem, predomina modelos treinados pra uma única unidade ou série. Mesmo quando tem várias unidades [...] o objetivo é generalizar um modelo pra novas unidades, e não analisar junto os resultados de modelos dedicados à cada unidade, como a gente propõe nesse trabalho.
>
> **3.2.4 Avaliação na ausência de rótulos e definição de limiares (QP4)**
>
> Na minha opinião, a falta de rótulos verificados é um desafio central. Uma estratégia que aparece muito é a injeção de anomalias sintéticas [...] Quando não tem rótulos, os estudos recorre à evidências indiretas. Tombal (2026) analisa a sensibilidade ao limiar e a concordância entre IF e AE pelo índice de Jaccard [...] Esses resultados sustenta a hipótese de que a escolha do limiar influencia direto na quantidade de sinalizações e no equilíbrio entre falsos positivos e anomalias não detectadas.
>
> **3.2.5 Escopo das anomalias: local versus sistêmico (QP5)**
>
> Nenhum dos estudos selecionados tem como objetivo explícito separar falhas restritas à uma unidade de eventos que afeta ao mesmo tempo várias unidades ou a infraestrutura de coleta. [...] Essa lacuna é muito importante pra campi universitários, aonde vários prédios compartilha a mesma rede de média tensão e a mesma infraestrutura de telemetria. [...]
>
> **3.3 Síntese**
>
> A análise comparativa permite achar quatro lacunas principais. A primeira é o foco em uma única unidade ou sinal [...] A segunda é a pouca atenção à qualidade da telemetria [...] A terceira é a dependência de rótulos ou de falhas sintéticas [...] A quarta, e mais importante pra esse trabalho, é a falta de distinção entre anomalias locais e sistêmicas: nenhum estudo selecionado separa de forma explícita falhas restritas à uma unidade de eventos simultâneos em várias unidades. [...]

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 🤖 IA (Resposta gerada)                                                      │
└──────────────────────────────────────────────────────────────────────────────┘

```

Aqui está a versão revisada do seu texto. As principais mudanças realizadas para corrigir os erros de português e adequá-lo ao padrão acadêmico foram:

* **Eliminação de informalidade e tom pessoal:** remoção de marcas como *"a gente"*, *"na minha opinião"*, *"tipo"*, *"dá pra ver"* e *"pra"*, substituindo-as por construções impessoais e vocabulário técnico mais preciso.

* **Ajuste de concordância verbal e nominal:** correção de verbos no singular com sujeitos no plural (ex.: *"os critérios foi aplicado"* → *"foram aplicados"*; *"os estudos cobre"* → *"cobrem"*; *"vários prédios compartilha"* → *"compartilham"*).

* **Pontuação, crase e conectivos:** retirada de vírgulas entre sujeito e verbo, correção de *"mais"* por *"mas"*, de *"aonde"* por *"em que"* e remoção de crases indevidas antes de artigos indefinidos e palavras no plural sem artigo (ex.: *"à uma unidade"*, *"à evidências"*).

### Texto revisado

**3 Estado da Arte**

Neste capítulo, apresenta-se o estado da arte em detecção de anomalias e falhas em séries temporais de grandezas elétricas por meio de aprendizado de máquina. A análise fundamenta-se em uma revisão sistemática da literatura \[...\]

**3.1 Revisão sistemática da literatura**

A revisão sistemática da literatura (RSL) teve como objetivo identificar como o aprendizado de máquina vem sendo aplicado à detecção de anomalias em dados de energia elétrica, com atenção aos tipos de dados empregados, ao tratamento da qualidade das medições, aos algoritmos utilizados e à avaliação dos resultados sem rótulos confiáveis de falhas. \[...\]

**3.1.1 Questões de pesquisa e estratégia de busca**

Foram definidas cinco questões de pesquisa (QP), que orientaram a busca, a extração e a análise \[...\] A busca foi conduzida nas bases IEEE Xplore e Scopus, com última atualização em 3 de novembro de 2026, abrangendo publicações a partir de 2021. \[...\]

**3.1.2 Critérios de seleção e extração de dados**

Os critérios de inclusão (IC) e exclusão (EC) da Tabela 3.1 foram aplicados em duas etapas: triagem por título, resumo e palavras-chave, seguida de leitura completa dos estudos pré-selecionados. As revisões de literatura recuperadas foram utilizadas apenas como apoio à fundamentação teórica. \[...\]

**3.1.3 Visão geral dos estudos selecionados**

O processo de identificação e seleção dos estudos foi documentado segundo o fluxo PRISMA \[...\] A busca nas bases retornou 356 registros (331 no Scopus e 25 no IEEE Xplore), sem duplicatas entre as duas bases. Além disso, 6 estudos foram incluídos a partir de outras fontes, por meio de busca manual e consulta a referências de trabalhos já selecionados. \[...\]

**3.1.4 Panorama bibliométrico**

A análise bibliométrica foi realizada sobre os registros exportados da base Scopus, por ser a fonte com maior volume e com metadados completos de autoria, afiliação e citações \[...\] A idade média de pouco mais de dois anos e o crescimento do número de documentos, de 38 em 2021 para 72 em 2024, confirmam que se trata de uma literatura recente e em expansão. A produção é liderada pela China, tanto em volume quanto em citações \[...\] a participação brasileira é pouco expressiva, o que reforça a relevância de estudos aplicados à infraestrutura nacional. \[...\]

**3.1.5 Síntese dos resultados da revisão**

A revisão evidencia um campo em crescimento, com forte presença de métodos de aprendizado profundo e com aplicações concentradas em redes elétricas, sistemas fotovoltaicos e medidores residenciais. Os estudos primários selecionados mostram avanços consistentes na modelagem de séries temporais elétricas, mas também indicam que a maior parte das propostas analisa uma única unidade ou um único sinal agregado \[...\]

**3.2 Trabalhos relacionados**

A partir dos 17 estudos primários selecionados, discute-se criticamente o estado da arte, organizando a análise segundo as questões de pesquisa definidas na Seção 3.1.1.

**3.2.1 Dados, domínios e grandezas analisadas (QP1)**

Os estudos selecionados cobrem um espectro amplo de aplicações. O grupo mais próximo deste trabalho analisa o consumo de energia em edificações. \[...\] Em contexto institucional, Tombal (2026) analisa o monitoramento elétrico de um hospital, com mais de 3,4 milhões de observações e 103 variáveis elétricas \[...\] o estudo mais próximo, em escala e em diversidade de grandezas, da base da UFMA. \[...\] Observa-se, portanto, que a maior parte dos estudos utiliza uma grandeza principal (consumo ou potência ativa) ou um conjunto de variáveis de um único ponto de medição. \[...\]

**3.2.2 Qualidade e preparação dos dados (QP2)**

O tratamento da qualidade dos dados aparece de forma explícita em poucos estudos. Tombal (2026) dedica uma etapa específica à triagem de qualidade, que reduziu a base de 3.429.555 para 3.076.297 observações e eliminou uma variável constante antes da modelagem \[...\] De modo geral, os estudos não discutem falhas de comunicação, lacunas prolongadas ou duplicatas de registro — problemas recorrentes em sistemas reais de telemetria, como o Green Framework. \[...\]

**3.2.3 Métodos de detecção (QP3)**

Kain e Raju (2026) comparam Isolation Forest (IF), Local Outlier Factor (LOF) e Análise de Componentes Principais (PCA) e mostram que os métodos capturam fenômenos distintos \[...\] Os autoencoders (AE) constituem a família mais frequente no conjunto selecionado. \[...\] Quanto à forma de modelagem, predominam modelos treinados para uma única unidade ou série. Mesmo quando há várias unidades \[...\] o objetivo é generalizar um modelo para novas unidades, e não analisar em conjunto os resultados de modelos dedicados a cada unidade, como se propõe neste trabalho.

**3.2.4 Avaliação na ausência de rótulos e definição de limiares (QP4)**

A ausência de rótulos verificados é reconhecida como um desafio central. Uma estratégia recorrente é a injeção de anomalias sintéticas \[...\] Quando não há rótulos, os estudos recorrem a evidências indiretas. Tombal (2026) analisa a sensibilidade ao limiar e a concordância entre IF e AE pelo índice de Jaccard \[...\] Esses resultados sustentam a hipótese de que a escolha do limiar influencia diretamente a quantidade de sinalizações e o equilíbrio entre falsos positivos e anomalias não detectadas.

**3.2.5 Escopo das anomalias: local versus sistêmico (QP5)**

Nenhum dos estudos selecionados tem como objetivo explícito distinguir falhas restritas a uma unidade de eventos que afetam simultaneamente várias unidades ou a infraestrutura de coleta. \[...\] Essa lacuna é especialmente relevante para campi universitários, em que vários prédios compartilham a mesma rede de média tensão e a mesma infraestrutura de telemetria. \[...\]

**3.3 Síntese**

A análise comparativa permite identificar quatro lacunas principais. A primeira é o foco em uma única unidade ou sinal \[...\] A segunda é a pouca atenção à qualidade da telemetria \[...\] A terceira é a dependência de rótulos ou de falhas sintéticas \[...\] A quarta, e mais relevante para este trabalho, é a ausência de distinção entre anomalias locais e sistêmicas: nenhum estudo selecionado separa explicitamente falhas restritas a uma unidade de eventos simultâneos em várias unidades. \[...\]

```
└──────────────────────────────────────────────────────────────────────────────┘

```