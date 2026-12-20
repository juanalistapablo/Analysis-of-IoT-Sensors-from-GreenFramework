# Documentação de Prompt — Revisão Textual (Materiais e Métodos)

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
> **4 Materiais e Métodos**
>
> Esse capítulo vai descrever os dados e os procedimentos do estudo de caso que a gente fez no campus da UFMA [...]
>
> **4.1 Base de dados e coleta**
>
> Os dados vem dos medidores eletrônicos multimedida instalados nas subestações de sete edificações da UFMA: CCET, PF, CCH, CCSO, ODONTO, IEE e BIO. Os equipamentos registra grandezas elétricas trifásicas e parâmetros internos de operação, mandando pacotes em formato JSON até um banco de dados PostgreSQL mantido pelo projeto GreenFramework (SANTOS JUNIOR, 2025). [...] A separação por edificação, evita que, em uma escala única, o consumo rotineiro dos prédios maiores seja confundido com anomalia ou que falhas de prédios menores sejam diluídas na variância global do campus.
>
> **4.2 Diagnóstico exploratório da base**
>
> Antes de detectar anomalias, é preciso caracterizar o comportamento normal de cada edificação (TUKEY, 1977; CHANDOLA; BANERJEE; KUMAR, 2009). [...]
>
> **4.2.1 Cobertura e seleção temporal**
>
> Os 22 arquivos mensais exportados soma 2.341.329 leituras. Depois de tirar 403.842 duplicatas de exportação (17,2%), sobrou 1.937.487 leituras válidas, sincronizadas em 185.566 janelas de 5 minutos por prédio (Tabela 4.2). [...] A base tem dois padrões de interrupção: lacunas globais, aonde nenhum medidor registra leituras, compatíveis com falhas na ingestão central; e indisponibilidades locais, restritas à um medidor [...]
>
> **4.2.2 Perfis elétricos das edificações**
>
> O consumo dos prédios, é não estacionário e governado por três fatores: a ocupação, a geração distribuída (GD) fotovoltaica, que deixa a potência líquida negativa quando a geração é maior que a demanda (SANTOS JUNIOR, 2025), e o calendário acadêmico. [...] A entrada de novas usinas fotovoltaicas muda a curva de carga pra sempre e foi tratada como mudança de regime (concept drift) (GAMA et al., 2014), e não como anomalia. [...]
>
> **4.2.3 Comparação espacial da tensão**
>
> Como as subestações compartilha o barramento de $13,8\text{ kV}$ (SANTOS JUNIOR, 2025), a sobreposição da tensão da fase A dos prédios separa fenômenos sistêmicos, simultâneos em vários prédios, de falhas locais. [...] Em setembro de 2025, os prédios oscilaram em sincronia, com vales nos horários de pico e aumento da tensão à noite e nas férias. O CCET operou o tempo todo cerca de $10\text{ V}$ abaixo dos outros [...]
>
> **4.2.4 Estudos de caso**
>
> Cinco episódios mostra as principais combinações da taxonomia da Tabela 2.1 e estão resumidos na Tabela 4.5 [...] Na lacuna de comunicação no CCET (07/07/2025), não teve leituras entre cerca de 8h e 15h na potência, nas tensões e nas correntes. [...] No desperdício noturno no PF (16/10/2026), a carga ficou em cerca de metade da demanda diurna durante toda a madrugada, com corrente sustentada em torno de $200\text{ A}$ — tipo um padrão de climatização deixada ligada, sem defeito de medição. [...]
>
> **4.2.5 Implicações para a modelagem**
>
> Os episódios identificados formou um catálogo de 25 eventos de referência, usado na avaliação (Seção 4.4), e serviu de base pra cinco diretrizes pro pipeline [...]
>
> **4.3 Pipeline de detecção em três camadas**
>
> Na minha opinião, a premissa da arquitetura é não jogar as medições brutas direto em um único modelo de aprendizado de máquina. Misturar falhas de comunicação com distúrbios elétricos contamina o padrão nominal aprendido, e juntar vários prédios na entrada de uma mesma rede fragiliza a inferência sempre que um medidor fica sem dados. Por isso, seguindo o desacoplamento temporal-espacial da Seção 2.5, a gente organizou o fluxo em três camadas sequenciais [...]
>
> **4.3.1 Camada 1: sanitização determinística da telemetria**
>
> A Camada 1 processa um prédio por vez e faz quatro operações: catálogo de infraestrutura, grade sincronizada de 5 minutos, filtro de congelamento e micro-lacunas. [...]
>
> **4.3.2 Atributos, normalização e divisão cronológica**
>
> Cada prédio teve 16 atributos de entrada, em dois grupos [...] O codificador recebe os 16 canais, mais o decodificador reconstrói e a perda avalia só os 7 canais elétricos, pra que o erro baixo nas variáveis de calendário não esconda desvios elétricos. [...] Pra evitar vazamento temporal, a divisão foi cronológica e independente por prédio (OYEDEJI; OLUKANMI, 2026) [...]
>
> **4.3.3 Camada 2: modelos individualizados por edificação**
>
> O detector principal é um LSTM-AE (Seção 2.4.3). [...] Como o histórico de treinamento tem anomalias reais não rotuladas, o protocolo em duas fases de Oyedeji e Olukanmi (2026) foi adaptado em três etapas [...] As janelas deslizantes, com passo de 5 minutos, foi formada só em trechos contínuos, sem lacunas nem congelamentos. [...] Como modelo de referência (baseline) de outra família, a gente treinou em cada prédio um Isolation Forest com 150 árvores sobre as mesmas janelas. [...]
>
> **4.3.4 Limiares e atribuição por grandeza elétrica**
>
> Os limiares foi definido por percentis empíricos do erro na validação da Fase 2 (Seção 2.6): P90, pra triagem ampla; P95, limiar principal; e P99, pra falhas críticas. [...] O predomínio das tensões indica afundamentos ou zeramentos; a concentração em uma fase de corrente indica desequilíbrio ou sobrecarga monofásica; e o predomínio da potência ativa indica desperdício, distorção de carga ou evento extraordinário.
>
> **4.3.5 Camada 3: cruzamento espacial do campus**
>
> Na Camada 3, o desvio espacial de tensão foi calculado sobre a média trifásica normalizada $\overline{V}_i(t)$ de cada prédio $i$, em relação aos prédios com dados válidos no mesmo instante. [...] Sem usar uma segunda rede neural, os alertas acima de P95 dos sete modelos foi agrupado por instante de 5 minutos, contando quantos prédios disparou ao mesmo tempo com erro dominante em tensão ou em carga [...]
>
> **4.3.6 Implementação**
>
> O pipeline foi feito em Python 3.12, com PyTorch (CPU), Scikit-learn, Pandas, NumPy e Matplotlib, e rodou em um notebook com processador Intel Core i5 e 8 GB de RAM, sem GPU. [...]
>
> **4.4 Protocolo de avaliação**
>
> Na falta de rótulos completos, a avaliação se baseou em três evidências complementares. A primeira é o catálogo de 25 eventos de referência do diagnóstico exploratório, onde 23 tem janelas válidas na Camada 2. [...] A segunda evidência é a concordância entre os alertas do LSTM-AE e do Isolation Forest no conjunto de teste, medida pelo índice de Jaccard [...] A terceira é a coerência física, verificada pela grandeza dominante e pela associação dos alertas aos eventos de infraestrutura da Camada 1.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 🤖 IA (Resposta gerada)                                                      │
└──────────────────────────────────────────────────────────────────────────────┘
```

Aqui está a versão revisada do seu texto. As principais mudanças realizadas para corrigir os erros de português e adequá-lo ao padrão acadêmico foram:

* **Remoção de oralidade e pessoalidade:** substituição de expressões informais como *"a gente"*, *"na minha opinião"*, *"tipo"*, *"pra"*, *"rodou"* e *"jogar"* por construções impessoais e termos técnicos adequados ao registro científico.
* **Correção de concordância verbal e nominal:** ajuste de verbos que não concordavam com o sujeito no plural (ex.: *"os dados vem"* → *"provêm"*; *"os arquivos soma"* → *"somam"*; *"os alertas foi agrupado"* → *"foram agrupados"*).
* **Pontuação, crase e conectivos:** retirada de vírgulas entre sujeito e verbo, correção de *"mais"* por *"mas"*, de *"onde/aonde"* por *"em que/dos quais"* e remoção de crase indevida antes de artigo indefinido (*"à um medidor"* → *"a um medidor"*).

### Texto revisado

**4 Materiais e Métodos**

Este capítulo descreve os dados e os procedimentos do estudo de caso conduzido no campus da UFMA [...]

**4.1 Base de dados e coleta**

Os dados provêm dos medidores eletrônicos multimedida instalados nas subestações de sete edificações da UFMA: CCET, PF, CCH, CCSO, ODONTO, IEE e BIO. Os equipamentos registram grandezas elétricas trifásicas e parâmetros internos de operação, transmitindo pacotes em formato JSON até um banco de dados PostgreSQL mantido pelo projeto GreenFramework (SANTOS JUNIOR, 2025). [...] A separação por edificação evita que, em uma escala única, o consumo rotineiro dos prédios maiores seja confundido com anomalia ou que falhas de prédios menores sejam diluídas na variância global do campus.

**4.2 Diagnóstico exploratório da base**

Antes de detectar anomalias, é necessário caracterizar o comportamento normal de cada edificação (TUKEY, 1977; CHANDOLA; BANERJEE; KUMAR, 2009). [...]

**4.2.1 Cobertura e seleção temporal**

Os 22 arquivos mensais exportados somam 2.341.329 leituras. Após a remoção de 403.842 duplicatas de exportação (17,2%), restaram 1.937.487 leituras válidas, sincronizadas em 185.566 janelas de 5 minutos por prédio (Tabela 4.2). [...] A base apresenta dois padrões de interrupção: lacunas globais, em que nenhum medidor registra leituras, compatíveis com falhas na ingestão central; e indisponibilidades locais, restritas a um medidor [...]

**4.2.2 Perfis elétricos das edificações**

O consumo dos prédios é não estacionário e governado por três fatores: a ocupação, a geração distribuída (GD) fotovoltaica, que torna a potência líquida negativa quando a geração supera a demanda (SANTOS JUNIOR, 2025), e o calendário acadêmico. [...] A entrada de novas usinas fotovoltaicas altera a curva de carga de forma permanente e foi tratada como mudança de regime (concept drift) (GAMA et al., 2014), e não como anomalia. [...]

**4.2.3 Comparação espacial da tensão**

Como as subestações compartilham o barramento de $13,8\text{ kV}$ (SANTOS JUNIOR, 2025), a sobreposição da tensão da fase A dos prédios separa fenômenos sistêmicos, simultâneos em vários prédios, de falhas locais. [...] Em setembro de 2025, os prédios oscilaram em sincronia, com vales nos horários de pico e elevação da tensão à noite e nas férias. O CCET operou permanentemente cerca de $10\text{ V}$ abaixo dos demais [...]

**4.2.4 Estudos de caso**

Cinco episódios ilustram as principais combinações da taxonomia da Tabela 2.1 e estão resumidos na Tabela 4.5 [...] Lacuna de comunicação no CCET (07/07/2025): não houve leituras entre cerca de 8h e 15h na potência, nas tensões e nas correntes. [...] Desperdício noturno no PF (16/10/2026): a carga permaneceu em cerca de metade da demanda diurna durante toda a madrugada, com corrente sustentada em torno de $200\text{ A}$ — padrão típico de climatização deixada ligada, sem defeito de medição. [...]

**4.2.5 Implicações para a modelagem**

Os episódios identificados formaram um catálogo de 25 eventos de referência, utilizado na avaliação (Seção 4.4), e fundamentaram cinco diretrizes para o pipeline [...]

**4.3 Pipeline de detecção em três camadas**

A premissa da arquitetura é não submeter as medições brutas diretamente a um único modelo de aprendizado de máquina. Misturar falhas de comunicação com distúrbios elétricos contamina o padrão nominal aprendido, e acoplar vários prédios na entrada de uma mesma rede fragiliza a inferência sempre que um medidor fica indisponível. Por isso, seguindo o desacoplamento temporal-espacial da Seção 2.5, o fluxo foi organizado em três camadas sequenciais [...]

**4.3.1 Camada 1: sanitização determinística da telemetria**

A Camada 1 processa um prédio por vez e aplica quatro operações: catálogo de infraestrutura, grade sincronizada de 5 minutos, filtro de congelamento e micro-lacunas. [...]

**4.3.2 Atributos, normalização e divisão cronológica**

Cada prédio contou com 16 atributos de entrada, em dois grupos [...] O codificador recebe os 16 canais, mas o decodificador reconstrói e a perda avalia apenas os 7 canais elétricos, de modo que o erro baixo nas variáveis de calendário não mascare desvios elétricos. [...] Para evitar vazamento temporal, a divisão foi cronológica e independente por prédio (OYEDEJI; OLUKANMI, 2026) [...]

**4.3.3 Camada 2: modelos individualizados por edificação**

O detector principal é um LSTM-AE (Seção 2.4.3). [...] Como o histórico de treinamento contém anomalias reais não rotuladas, o protocolo em duas fases de Oyedeji e Olukanmi (2026) foi adaptado em três etapas [...] As janelas deslizantes, com passo de 5 minutos, foram formadas apenas em trechos contínuos, sem lacunas nem congelamentos. [...] Como modelo de referência (baseline) de outra família, treinou-se em cada prédio um Isolation Forest com 150 árvores sobre as mesmas janelas. [...]

**4.3.4 Limiares e atribuição por grandeza elétrica**

Os limiares foram definidos por percentis empíricos do erro na validação da Fase 2 (Seção 2.6): P90, para triagem ampla; P95, limiar principal; e P99, para falhas críticas. [...] O predomínio das tensões indica afundamentos ou zeramentos; a concentração em uma fase de corrente indica desequilíbrio ou sobrecarga monofásica; e o predomínio da potência ativa indica desperdício, distorção de carga ou evento extraordinário.

**4.3.5 Camada 3: cruzamento espacial do campus**

Na Camada 3, o desvio espacial de tensão foi calculado sobre a média trifásica normalizada $\overline{V}_i(t)$ de cada prédio $i$, em relação aos prédios com dados válidos no mesmo instante. [...] Sem empregar uma segunda rede neural, os alertas acima de P95 dos sete modelos foram agrupados por instante de 5 minutos, contando-se quantos prédios dispararam simultaneamente com erro dominante em tensão ou em carga [...]

**4.3.6 Implementação**

O pipeline foi implementado em Python 3.12, com PyTorch (CPU), Scikit-learn, Pandas, NumPy e Matplotlib, e executado em um notebook com processador Intel Core i5 e 8 GB de RAM, sem GPU. [...]

**4.4 Protocolo de avaliação**

Na ausência de rótulos completos, a avaliação baseou-se em três evidências complementares. A primeira é o catálogo de 25 eventos de referência do diagnóstico exploratório, dos quais 23 têm janelas válidas na Camada 2. [...] A segunda evidência é a concordância entre os alertas do LSTM-AE e do Isolation Forest no conjunto de teste, medida pelo índice de Jaccard [...] A terceira é a coerência física, verificada pela grandeza dominante e pela associação dos alertas aos eventos de infraestrutura da Camada 1.

```
└──────────────────────────────────────────────────────────────────────────────┘
```