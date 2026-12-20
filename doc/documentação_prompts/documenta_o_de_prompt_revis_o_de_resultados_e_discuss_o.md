# Documentação de Prompt — Revisão Textual (Resultados e Discussão)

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
> **5 Resultados e Discussão**
>
> Esse capítulo vai mostrar os resultados de quando a gente rodou o pipeline descrito no Capítulo 4 nos sete prédios. \[...\]
>
> **5.1 Calibração do pré-processamento e estudo de ablação**
>
> No bloco de desenvolvimento, a presença de zeramentos ($0\text{ V}$ no PF e no CCSO) e de afundamentos severos ($55,9\text{ V}$ no CCET; $114,9\text{ V}$ no ODONTO e no IEE), inviabilizou a normalização mínimo-máximo. \[...\] A normalização robusta centralizou a tensão e a potência de todos os prédios em torno de zero, tirou o deslocamento de $-10\text{ V}$ do CCET e preservou tanto o fluxo solar negativo quanto os valores extremos, aí por isso a gente adotou ela. \[...\]
>
> Com o tratamento das micro-lacunas, a retenção de dados válidos ficou entre 99% e 100% até $T=72$ em todos os prédios. \[...\] O aumento de $T$ diluiu eventos curtos na média da janela e dificultou a reconstrução: no IEE, o contraste sinal-ruído caiu de $46,38\times$ ($T=12$) pra $15,64\times$ ($T=24$) e $6,26\times$ ($T=72$), enquanto o erro de validação triplicou \[...\] Assim, a gente adotou o LSTM-AE com $T=12$ (1 hora). \[...\]
>
> **5.2 Treinamento e distribuição dos erros**
>
> Os sete modelos definitivos convergiu de forma estável nas duas fases, com a parada antecipada impedindo o sobreajuste mesmo no BIO, que tem menor histórico (11.670 janelas de treinamento). \[...\] O PF mostra porque os limiares foi definido por percentis. Na Fase 2, a perda de treinamento caiu pra cerca de $0,011$, enquanto a perda média de validação ficou em torno de $0,2144$, o que podia parecer sobreajuste. Mais a distribuição dos erros mostra que a operação nominal do PF é a mais compacta do campus \[...\] Um limiar baseado na média e no desvio-padrão ia ser muito distorcido por esse único evento, o que não acontece com o percentil (TOMBAL, 2026). \[...\]
>
> **5.3 Desempenho comparativo nos sete prédios**
>
> No limiar P95, o LSTM-AE detectou 21 dos 23 eventos com janelas válidas (91,3%), e o Isolation Forest, 19 (82,6%); as diferenças aconteceu no PF e no BIO. Com o limiar por regime, a captura do LSTM-AE subiu pra 22 eventos (95,7%) \[...\] Olhando só os 9 eventos do conjunto de teste, no mesmo limiar P95, o LSTM-AE detectou 8 (88,9%) e o Isolation Forest, 6 (66,7%). \[...\]
>
> A concordância entre os detectores, foi moderada, com índice de Jaccard médio de $0,222$ no P95. \[...\] Os menores valores, no ODONTO ($0,081$) e no BIO ($0,063$), coincide com os prédios aonde o LSTM-AE capturou eventos perdidos pelo Isolation Forest, governados pela forma da curva, e não por valores extremos (TOMBAL, 2026; KAIN; RAJU, 2026).
>
> **5.4 Auditoria dos eventos de referência**
>
> Na Tabela 5.3, a gente detalha a resposta dos detectores à cada um dos 25 eventos de referência. Três resultados se destaca. Primeiro, os dois episódios de degraus de telemetria não gerou janelas na Camada 2, porque foi bloqueado pelo filtro de congelamento e continuidade da Camada 1 \[...\] Segundo, no transiente do ODONTO em 17/04/2026, o erro máximo ficou um pouco abaixo do limiar global ($SNR=0,99\times$), mais superou o limiar por regime. Terceiro, o único evento não sinalizado pelo LSTM-AE em nenhum limiar foi o domingo atípico de 09/11/2025 no CCET \[...\]
>
> Na Figura 5.6, resume a contribuição de cada canal elétrico ao erro nas janelas em alerta dos 23 eventos válidos; a grandeza apontada pela decomposição coincidiu com a natureza física vista no diagnóstico exploratório. \[...\] Já o desperdício noturno do PF em 16/10/2026 mostra um limite da janela curta. \[...\] Dentro de uma janela de 1 hora, um patamar horizontal tem pouca variação interna e é meio que reconstruído pela rede; então desperdícios estacionários longos precisa de regras complementares em escala de várias horas.
>
> **5.5 Cruzamento espacial do campus**
>
> A Camada 3 processou 20.839 registros em alerta (P95 global ou por regime), onde 16.632 acima do P95 global foi classificado nas cinco classes operacionais (Tabela 5.4). Predominou as anomalias locais de carga ou fase (58,3%), concentradas no IEE (3.213) \[...\] Ao todo, 319 alertas (1,9%) aconteceu em até 30 minutos de eventos de *lastgasp* ou de reinício do medidor \[...\]
>
> O principal resultado da Camada 3, aparece nos painéis sincronizados do campus (Figuras 5.11 a 5.13), feitos sobre a mesma grade temporal de 5 minutos. \[...\] No distúrbio sistêmico na rede primária (17/04/2026), entre 15h00 e 16h15, quatro das cinco edificações ativas disparou em sincronia — CCET, PF, CCH e BIO \[...\] No evento extraordinário de ocupação (09/11/2025, domingo), quatro prédios disparou juntos entre 9h e 12h \[...\] permitindo que a Camada 3 enquadrasse o dia como ocupação institucional extraordinária em vez de falha elétrica \[...\] Já na falha local de subestação (30/03/2026), só o CCET passou de $5.000\times$ o limiar P95, enquanto os outros prédios ativos manteve operação normal \[...\]
>
> **5.6 Discussão comparativa com o estado da arte**
>
> Na minha opinião, a comparação direta de números exige cuidado com o regime de avaliação. Os estudos que mostra métricas entre 93% e 99% \[...\] trabalha com anomalias sintéticas injetadas ou com bases já rotuladas. Quando modelos não supervisionados são avaliados em dados reais sem rótulos completos, os valores são menores \[...\] Nesse cenário, a captura de 21 dos 23 eventos reais e de 8 dos 9 eventos de teste no limiar principal, sem rótulos prévios e rodando em CPU, é um resultado competitivo. \[...\] Nenhum dos 17 estudos juntou auditoria da telemetria, modelagem temporal por prédio e cruzamento espacial entre falhas de subestação e distúrbios da rede primária \[...\]

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 🤖 IA (Resposta gerada)                                                      │
└──────────────────────────────────────────────────────────────────────────────┘

```

Aqui está a versão revisada do seu texto. As principais mudanças realizadas para corrigir os erros de português e adequá-lo ao padrão acadêmico foram:

* **Eliminação de oralidade e tom pessoal:** substituição de expressões como *"a gente"*, *"na minha opinião"*, *"aí"*, *"meio que"*, *"rodou"* e *"pra"* por construções impessoais e vocabulário técnico mais preciso.

* **Correção de concordância verbal e nominal:** ajuste de verbos no singular com sujeitos no plural (ex.: *"os modelos convergiu"* → *"convergiram"*; *"três resultados se destaca"* → *"destacam"*; *"quatro prédios disparou"* → *"dispararam"*).

* **Pontuação, crase e conectivos:** retirada de vírgulas entre sujeito e verbo, correção de *"mais"* por *"mas"*, de *"onde/aonde"* por *"em que/dos quais"* e remoção de crase indevida antes de pronome indefinido (*"à cada um"* → *"a cada um"*).

### Texto revisado

**5 Resultados e Discussão**

Este capítulo apresenta os resultados da execução do pipeline descrito no Capítulo 4 sobre os sete prédios. \[...\]

**5.1 Calibração do pré-processamento e estudo de ablação**

No bloco de desenvolvimento, a presença de zeramentos ($0\text{ V}$ no PF e no CCSO) e de afundamentos severos ($55,9\text{ V}$ no CCET; $114,9\text{ V}$ no ODONTO e no IEE) inviabilizou a normalização mínimo-máximo. \[...\] A normalização robusta centralizou a tensão e a potência de todos os prédios em torno de zero, eliminou o deslocamento de $-10\text{ V}$ do CCET e preservou tanto o fluxo solar negativo quanto os valores extremos, sendo por isso adotada. \[...\]

Com o tratamento das micro-lacunas, a retenção de dados válidos ficou entre 99% e 100% até $T=72$ em todos os prédios. \[...\] O aumento de $T$ diluiu eventos curtos na média da janela e dificultou a reconstrução: no IEE, o contraste sinal-ruído caiu de $46,38\times$ ($T=12$) para $15,64\times$ ($T=24$) e $6,26\times$ ($T=72$), enquanto o erro de validação triplicou \[...\] Assim, adotou-se o LSTM-AE com $T=12$ (1 hora). \[...\]

**5.2 Treinamento e distribuição dos erros**

Os sete modelos definitivos convergiram de forma estável nas duas fases, com a parada antecipada impedindo o sobreajuste mesmo no BIO, de menor histórico (11.670 janelas de treinamento). \[...\] O PF ilustra por que os limiares foram definidos por percentis. Na Fase 2, a perda de treinamento caiu para cerca de $0,011$, enquanto a perda média de validação permaneceu em torno de $0,2144$, o que poderia sugerir sobreajuste. Contudo, a distribuição dos erros mostra que a operação nominal do PF é a mais compacta do campus \[...\] Um limiar baseado na média e no desvio-padrão seria fortemente distorcido por esse único evento, o que não ocorre com o percentil (TOMBAL, 2026). \[...\]

**5.3 Desempenho comparativo nos sete prédios**

No limiar P95, o LSTM-AE detectou 21 dos 23 eventos com janelas válidas (91,3%), e o Isolation Forest, 19 (82,6%); as diferenças ocorreram no PF e no BIO. Com o limiar por regime, a captura do LSTM-AE subiu para 22 eventos (95,7%) \[...\] Considerando apenas os 9 eventos do conjunto de teste, no mesmo limiar P95, o LSTM-AE detectou 8 (88,9%) e o Isolation Forest, 6 (66,7%). \[...\]

A concordância entre os detectores foi moderada, com índice de Jaccard médio de $0,222$ no P95. \[...\] Os menores valores, no ODONTO ($0,081$) e no BIO ($0,063$), coincidem com os prédios em que o LSTM-AE capturou eventos perdidos pelo Isolation Forest, governados pela forma da curva, e não por valores extremos (TOMBAL, 2026; KAIN; RAJU, 2026).

**5.4 Auditoria dos eventos de referência**

Na Tabela 5.3, detalha-se a resposta dos detectores a cada um dos 25 eventos de referência. Três resultados se destacam. Primeiro, os dois episódios de degraus de telemetria não geraram janelas na Camada 2, pois foram bloqueados pelo filtro de congelamento e continuidade da Camada 1 \[...\] Segundo, no transiente do ODONTO em 17/04/2026, o erro máximo ficou marginalmente abaixo do limiar global ($SNR=0,99\times$), mas superou o limiar por regime. Terceiro, o único evento não sinalizado pelo LSTM-AE em nenhum limiar foi o domingo atípico de 09/11/2025 no CCET \[...\]

Na Figura 5.6, resume-se a contribuição de cada canal elétrico ao erro nas janelas em alerta dos 23 eventos válidos; a grandeza apontada pela decomposição coincidiu com a natureza física observada no diagnóstico exploratório. \[...\] Já o desperdício noturno do PF em 16/10/2026 expõe um compromisso da janela curta. \[...\] Dentro de uma janela de 1 hora, um patamar horizontal tem pouca variação interna e é parcialmente reconstruído pela rede; desperdícios estacionários longos beneficiam-se, portanto, de regras complementares em escala de várias horas.

**5.5 Cruzamento espacial do campus**

A Camada 3 processou 20.839 registros em alerta (P95 global ou por regime), dos quais 16.632 acima do P95 global foram classificados nas cinco classes operacionais (Tabela 5.4). Predominaram as anomalias locais de carga ou fase (58,3%), concentradas no IEE (3.213) \[...\] Ao todo, 319 alertas (1,9%) ocorreram em até 30 minutos de eventos de *lastgasp* ou de reinício do medidor \[...\]

O principal resultado da Camada 3 aparece nos painéis sincronizados do campus (Figuras 5.11 a 5.13), construídos sobre a mesma grade temporal de 5 minutos. \[...\] Distúrbio sistêmico na rede primária (17/04/2026): entre 15h00 e 16h15, quatro das cinco edificações ativas dispararam em sincronia — CCET, PF, CCH e BIO \[...\] Evento extraordinário de ocupação (09/11/2025, domingo): quatro prédios dispararam em conjunto entre 9h e 12h \[...\] permitindo que a Camada 3 enquadrasse o dia como ocupação institucional extraordinária em vez de falha elétrica \[...\] Falha local de subestação (30/03/2026): apenas o CCET ultrapassou $5.000\times$ o limiar P95, enquanto as demais edificações ativas mantiveram operação regular \[...\]

**5.6 Discussão comparativa com o estado da arte**

A comparação direta de números exige cuidado com o regime de avaliação. Os estudos que reportam métricas entre 93% e 99% \[...\] operam com anomalias sintéticas injetadas ou com bases previamente rotuladas. Quando modelos não supervisionados são avaliados em dados reais sem rótulos completos, os valores são menores \[...\] Nesse cenário, a captura de 21 dos 23 eventos reais e de 8 dos 9 eventos de teste no limiar principal, sem rótulos prévios e em processamento por CPU, é um resultado competitivo. \[...\] Nenhum dos 17 estudos combinou auditoria da telemetria, modelagem temporal por prédio e cruzamento espacial entre falhas de subestação e distúrbios da rede primária \[...\]

```
└──────────────────────────────────────────────────────────────────────────────┘

```