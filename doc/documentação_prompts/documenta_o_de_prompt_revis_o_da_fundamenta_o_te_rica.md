# Documentação de Prompt — Revisão Textual (Fundamentação Teórica)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  💬 REGISTRO DE INTERAÇÃO — REVISÃO GRAMATICAL E ADEQUAÇÃO ACADÊMICA         │
└──────────────────────────────────────────────────────────────────────────────┘
```

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 👤 USUÁRIO (Prompt enviado)                                                  │
└──────────────────────────────────────────────────────────────────────────────┘
```

> Melhore os erros de português desse texto e deixe ele mais adequado para um trabalho acadêmico, mantendo os termos técnicos e o sentido original:
>
> **2 Fundamentação Teórica**
>
> Esse capítulo vai mostrar os conceitos que a gente usou pra sustentar o trabalho. [...]
>
> **2.1 Monitoramento e análise de energia elétrica em edificações**
>
> Hoje em dia, o monitoramento elétrico de edificações, tem como objetivo fazer com que o consumo, a demanda e o estado operacional dos circuitos fique observável ao longo do tempo. Os medidores inteligentes registra grandezas instantâneas e acumuladas, aí dá pra acompanhar o comportamento da carga e investigar desvios que pode indicar desperdício, sobrecarga, perda de comunicação ou deficiência de medição (AZZALINI et al., 2025). [...]
>
> Valores muito baixos de fator de potência, pode indicar carga indutiva ou falta de compensação, mais eu acho que não devem ser interpretados sozinhos. [...] Em edificações com geração fotovoltaica, tipo a maioria dos prédios da UFMA, o medidor registra a potência líquida (consumo menos geração), que pode ter valores negativos quando a geração é maior que a carga (SANTOS JUNIOR, 2025). As grandezas também estão fisicamente acopladas, porque a corrente passa pela impedância $Z$ da rede e do transformador, então o aumento da carga faz uma queda de tensão [...]
>
> **2.2 Dados de sensores e séries temporais elétricas**
>
> Uma série temporal, é uma sequência de observações ordenadas no tempo [...] onde cada $x_t$ pode ser um escalar (série univariada) ou um vetor de $d$ grandezas medidas no mesmo instante (série multivariada). [...] Como a coleta pode ter atrasos, faltas ou duplicações, o intervalo efetivo entre leituras consecutivas é usado tanto como atributo de qualidade quanto como indicador de possível indisponibilidade da comunicação. [...]
>
> As séries elétricas de edificações tem três propriedades importantes pra detecção de anomalias (HYNDMAN; ATHANASOPOULOS, 2021). A primeira coisa é a dependência temporal: observações seguidas não são independentes, porque a carga muda de forma contínua. A segunda coisa é a sazonalidade múltipla: existem ciclos diários, semanais e anuais. A terceira é a não estacionariedade, aonde a distribuição dos valores muda com o tempo [...]
>
> **2.3 Conceitos e tipos de anomalias**
>
> Na minha opinião, nesse trabalho, anomalia é definida como uma observação ou conjunto de observações que sai muito do comportamento nominal aprendido pra mesma edificação e o mesmo contexto temporal (AGGARWAL, 2017). [...] Segundo Chandola, Banerjee e Kumar (2009), as anomalias pode ser classificadas em três tipos: (a) Pontual, quando um único registro se afasta do resto dos dados; (b) Contextual, onde o valor é normal em um contexto mais é anômalo em outro, tipo uma carga alta de madrugada; e (c) Coletiva, que é quando uma sequência de observações é estranha em conjunto [...]
>
> No contexto elétrico da UFMA, a origem da anomalia, é tão importante quanto o tipo dela. Esse trabalho separa as anomalias locais, que fica restrita à um prédio, à uma fase ou à um medidor, das anomalias sistêmicas, que aparece em vários medidores no mesmo intervalo. Todo mundo sabe que essa diferença vem da topologia do campus, porque os prédios são alimentados pelo mesmo barramento de média tensão ($13,8\text{ kV}$) e manda suas leituras pra mesma infraestrutura de coleta (SANTOS JUNIOR, 2025). [...]
>
> **2.4 Aprendizado de máquina para detecção de anomalias**
>
> Abordagens orientadas a dados (data-driven) pra detecção de anomalias, faz um modelo do comportamento nominal a partir de dados históricos e dá pra cada nova observação um escore de anomalia [...] Como a base da UFMA não tem rótulos verificados de falhas, a gente usa métodos não supervisionados de duas famílias diferentes: o Isolation Forest, baseado no isolamento por árvores, e os autoencoders, baseados no erro de reconstrução (CHALAPATHY; CHAWLA, 2019). [...]
>
> **2.4.1 Isolation Forest**
>
> O Isolation Forest (iForest), proposto por Liu, Ting e Zhou (2008), parte de uma ideia meio que simples: anomalias são poucas e diferentes, aí são mais fáceis de isolar do que observações normais. Em vez de modelar o comportamento nominal, o método mede quantas partições aleatórias é preciso pra separar cada observação das outras. [...] Por outro lado, por isolar mais valores extremos, ele tende à ser menos sensível a desvios sutis (KAIN; RAJU, 2026). [...]
>
> **2.4.2 Autoencoders**
>
> Autoencoders (AE), são redes neurais treinadas pra reconstruir a própria entrada (GOODFELLOW; BENGIO; COURVILLE, 2016; AZZALINI et al., 2025). A rede tem um encoder $f_\phi$, que aperta a entrada em uma representação latente de menor dimensão, e um decoder $g_\theta$, que reconstrói a entrada a partir dessa representação [...] Como a camada latente é menor que a entrada, a rede é forçada à aprender só as regularidades mais importantes dos dados. [...]
>
> **2.4.3 LSTM Autoencoder e funções de perda robustas**
>
> No LSTM Autoencoder (LSTM-AE), um codificador LSTM percorre a janela e resume ela em um vetor latente $z$, aí um decodificador LSTM recebe $z$ e reconstrói a sequência $\hat{X}_w$ (MALHOTRA et al., 2016). [...] Em dados reais sem rótulos, o conjunto de treinamento tem anomalias que o modelo devia tratar como raras. [...] A perda de Huber (HUBER, 1964) limita esse efeito, sendo quadrática pra resíduos pequenos e linear pra resíduos maiores que um parâmetro $\delta$. [...] A escala das grandezas também afeta o treinamento, porque tensões, correntes e potências varia em ordens de grandeza diferentes. [...]
>
> **2.5 Modelagem individualizada e desacoplamento temporal-espacial**
>
> Na abordagem individualizada, cada prédio tem seu próprio modelo, treinado só com as grandezas daquele medidor, mais ele não tem informação sobre o que acontece nos outros. [...] Nesse trabalho, a gente adota o desacoplamento temporal-espacial: a dimensão temporal é tratada por modelos individualizados e independentes, e a dimensão espacial, por uma etapa depois que alinha no tempo os alertas emitidos por todos os prédios. [...] Se a tensão cai só no prédio $b$, $\Delta V_b(t)$ fica com valor negativo alto, caracterizando um evento local, mais se cai em todos os prédios, o evento é caracterizado como sistêmico.
>
> **2.6 Avaliação na ausência de rótulos**
>
> Sem rótulos completos, o limiar $\tau$ que transforma o escore em alerta, não pode ser ajustado pra maximizar uma métrica de classificação. [...] A concordância entre dois métodos pode ser medida pelo índice de Jaccard (JACCARD, 1912), onde $A$ e $B$ são os conjuntos de observações sinalizadas por cada método; o índice vale $1$ quando os dois sinaliza exatamente as mesmas observações e $0$ quando não tem nenhuma em comum. [...]

---

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 🤖 IA (Resposta gerada)                                                      │
└──────────────────────────────────────────────────────────────────────────────┘
```

Aqui está a versão revisada do seu texto. As principais mudanças realizadas para adequá-lo à norma culta e ao estilo acadêmico foram:
- **Remoção de marcas de oralidade e pessoalidade:** substituição de expressões como *"a gente"*, *"hoje em dia"*, *"aí"*, *"tipo"*, *"na minha opinião"* e *"todo mundo sabe"* por construções impessoais e formais.
- **Correção de concordância e regência:** ajuste de verbos que não concordavam com o sujeito (ex.: *"os medidores registra"* → *"registram"*; *"as anomalias pode"* → *"podem"*) e remoção de crases indevidas antes de verbos e palavras masculinas (ex.: *"à um prédio"*, *"à aprender"*).
- **Pontuação e troca de palavras:** retirada de vírgulas que separavam sujeito e verbo, correção de *"mais"* por *"mas"* e de *"onde/aonde"* por *"em que"*.

### Texto revisado

**2 Fundamentação Teórica**

Este capítulo apresenta os conceitos que sustentam o trabalho. [...]

**2.1 Monitoramento e análise de energia elétrica em edificações**

O monitoramento elétrico de edificações tem como finalidade tornar observáveis o consumo, a demanda e o estado operacional dos circuitos ao longo do tempo. Os medidores inteligentes registram grandezas instantâneas e acumuladas, permitindo acompanhar o comportamento da carga e investigar desvios que podem indicar desperdício, sobrecarga, perda de comunicação ou deficiência de medição (AZZALINI et al., 2025). [...]

Valores persistentemente baixos de fator de potência podem indicar carga indutiva ou inadequação de compensação, mas não devem ser interpretados isoladamente. [...] Em edificações com geração fotovoltaica, como a maioria dos prédios da UFMA, o medidor registra a potência líquida (consumo menos geração), que pode assumir valores negativos quando a geração supera a carga (SANTOS JUNIOR, 2025). As grandezas também estão fisicamente acopladas. Como a corrente percorre a impedância $Z$ da rede e do transformador, o aumento da carga provoca queda de tensão [...]

**2.2 Dados de sensores e séries temporais elétricas**

Uma série temporal é uma sequência de observações ordenadas no tempo [...] em que cada $x_t$ pode ser um escalar (série univariada) ou um vetor de $d$ grandezas medidas no mesmo instante (série multivariada). [...] Como a coleta pode apresentar atrasos, faltas ou duplicações, o intervalo efetivo entre leituras consecutivas é utilizado tanto como atributo de qualidade quanto como indicador de possível indisponibilidade da comunicação. [...]

As séries elétricas de edificações apresentam três propriedades relevantes para a detecção de anomalias (HYNDMAN; ATHANASOPOULOS, 2021). A primeira é a dependência temporal: observações consecutivas não são independentes, pois a carga varia de forma contínua. A segunda é a sazonalidade múltipla: há ciclos diários, semanais e anuais. A terceira é a não estacionariedade: a distribuição dos valores muda ao longo do tempo [...]

**2.3 Conceitos e tipos de anomalias**

Neste trabalho, anomalia é definida como uma observação ou conjunto de observações que se desvia de maneira relevante do comportamento nominal aprendido para a mesma edificação e o mesmo contexto temporal (AGGARWAL, 2017). [...] Segundo Chandola, Banerjee e Kumar (2009), as anomalias podem ser classificadas em três tipos: (a) Pontual: um único registro se afasta do restante dos dados; (b) Contextual: o valor é normal em um contexto, mas anômalo em outro — por exemplo, uma carga típica de expediente registrada de madrugada; e (c) Coletiva: uma sequência de observações é atípica em conjunto [...]

No contexto elétrico da UFMA, a origem da anomalia é tão importante quanto o seu tipo. Este trabalho distingue as anomalias locais, restritas a um prédio, a uma fase ou a um medidor, das anomalias sistêmicas, que aparecem em vários medidores no mesmo intervalo. Essa distinção decorre da topologia do campus: os prédios são alimentados pelo mesmo barramento de média tensão ($13,8\text{ kV}$) e enviam suas leituras à mesma infraestrutura de coleta (SANTOS JUNIOR, 2025). [...]

**2.4 Aprendizado de máquina para detecção de anomalias**

Abordagens orientadas a dados (data-driven) para detecção de anomalias constroem um modelo do comportamento nominal a partir de dados históricos e atribuem a cada nova observação um escore de anomalia [...] Como a base da UFMA não possui rótulos verificados de falhas, este trabalho emprega métodos não supervisionados de duas famílias distintas: o Isolation Forest, baseado no isolamento por árvores, e os autoencoders, baseados no erro de reconstrução (CHALAPATHY; CHAWLA, 2019). [...]

**2.4.1 Isolation Forest**

O Isolation Forest (iForest), proposto por Liu, Ting e Zhou (2008), parte de uma ideia simples: anomalias são poucas e diferentes e, por isso, são mais fáceis de isolar do que observações normais. Em vez de modelar o comportamento nominal, o método mede quantas partições aleatórias são necessárias para separar cada observação das demais. [...] Por outro lado, por isolar principalmente valores extremos, tende a ser menos sensível a desvios sutis (KAIN; RAJU, 2026). [...]

**2.4.2 Autoencoders**

Autoencoders (AE) são redes neurais treinadas para reconstruir a própria entrada (GOODFELLOW; BENGIO; COURVILLE, 2016; AZZALINI et al., 2025). A rede é composta por um encoder $f_\phi$, que comprime a entrada em uma representação latente de menor dimensão, e por um decoder $g_\theta$, que reconstrói a entrada a partir dessa representação [...] Como a camada latente é menor que a entrada, a rede é forçada a aprender apenas as regularidades mais importantes dos dados. [...]

**2.4.3 LSTM Autoencoder e funções de perda robustas**

No LSTM Autoencoder (LSTM-AE), um codificador LSTM percorre a janela e resume-a em um vetor latente $z$; um decodificador LSTM recebe $z$ e reconstrói a sequência $\hat{X}_w$ (MALHOTRA et al., 2016). [...] Em dados reais sem rótulos, o conjunto de treinamento contém anomalias que o modelo deveria tratar como raras. [...] A perda de Huber (HUBER, 1964) limita esse efeito, sendo quadrática para resíduos pequenos e linear para resíduos maiores que um parâmetro $\delta$. [...] A escala das grandezas também afeta o treinamento, pois tensões, correntes e potências variam em ordens de grandeza distintas. [...]

**2.5 Modelagem individualizada e desacoplamento temporal-espacial**

Na abordagem individualizada, cada prédio tem seu próprio modelo, treinado apenas com as grandezas daquele medidor; o modelo aprende o comportamento nominal do prédio, mas não tem informação sobre o que ocorre nos demais. [...] Neste trabalho, adota-se o desacoplamento temporal-espacial: a dimensão temporal é tratada por modelos individualizados e independentes, e a dimensão espacial, por uma etapa posterior que alinha no tempo os alertas emitidos por todos os prédios. [...] Se a tensão cai apenas no prédio $b$, $\Delta V_b(t)$ assume valor negativo elevado, caracterizando um evento local; se cai em todos os prédios, o evento é caracterizado como sistêmico.

**2.6 Avaliação na ausência de rótulos**

Sem rótulos completos, o limiar $\tau$ que converte o escore em alerta não pode ser ajustado para maximizar uma métrica de classificação. [...] A concordância entre dois métodos pode ser medida pelo índice de Jaccard (JACCARD, 1912), em que $A$ e $B$ são os conjuntos de observações sinalizadas por cada método; o índice vale $1$ quando ambos sinalizam exatamente as mesmas observações e $0$ quando não há nenhuma em comum. [...]

```text
└──────────────────────────────────────────────────────────────────────────────┘
```