# -*- coding: utf-8 -*-
import os
import gc
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from EDA_Funcions.eda_utils import calcular_potencia_ativa_total
from EDA_Funcions.eda_graficos import preparar_dados_temporais

def carregar_coluna_especifica_todos(caminhos_dict, coluna_alvo="active_power.total", calcular_potencia=False):
    """
    Estratégia de Lote Otimizada:
    Carrega um prédio por vez, extrai APENAS a coluna de interesse, 
    junta numa matriz final super leve e destrói o dataframe original da RAM.
    """
    series_leves = {}

    for nome_predio, caminho in caminhos_dict.items():
        print(f"📥 Carregando e extraindo '{coluna_alvo}' de: {nome_predio}")
        try:
            # 1. Carrega o arquivo pesado
            df = pd.read_csv(caminho, low_memory=False)
            
            # 2. Se necessário, calcula a potência ativa total
            if calcular_potencia:
                df = calcular_potencia_ativa_total(df)
            
            # 3. Prepara o índice temporal
            df = preparar_dados_temporais(df, coluna_tempo='timestamp_leitura_anterior')
            
            # 4. Remove horários duplicados
            df = df[~df.index.duplicated(keep='last')]
            
            # 5. EXTRAÇÃO CIRÚRGICA: Pega só a coluna desejada e guarda num dicionário
            if coluna_alvo in df.columns:
                series_leves[nome_predio] = df[coluna_alvo].copy()
            else:
                print(f"⚠️ Aviso: Coluna '{coluna_alvo}' não encontrada em {nome_predio}.")
                
        except Exception as e:
            print(f"❌ Erro ao processar {nome_predio}: {e}")
            
        finally:
            # 6. DEFESA DE RAM: Destrói o dataframe gigante do prédio atual imediatamente
            if 'df' in locals():
                del df
            gc.collect()

    print("🧩 Juntando as extrações leves em um DataFrame único...")
    # Junta as Séries limpas lado a lado. O resultado é um DataFrame minúsculo na RAM.
    df_multivariado = pd.DataFrame(series_leves)
    df_multivariado = df_multivariado.sort_index()
    
    return df_multivariado

def plotar_series_sobrepostas(df_multivariado, ano, mes, coluna_alvo, pasta_destino="graficos_cruzados"):
    """
    Gera um gráfico de linhas sobrepostas para todos os prédios no mês especificado.
    """
    pasta_final = os.path.join(pasta_destino, f"sobreposicao_{coluna_alvo.replace('.', '_')}")
    os.makedirs(pasta_final, exist_ok=True)
    
    dados_mes = df_multivariado[(df_multivariado.index.year == ano) & (df_multivariado.index.month == mes)]
    
    if dados_mes.empty:
        return None

    fig, ax = plt.subplots(figsize=(20, 8))
    
    sns.lineplot(data=dados_mes, dashes=False, ax=ax, linewidth=1.5, alpha=0.8)
    
    ax.set_title(f"Comparação Temporal: {coluna_alvo} - Todos os Prédios ({mes:02d}/{ano})", fontsize=16)
    ax.set_ylabel(f"Valor ({coluna_alvo})", fontsize=12)
    ax.set_xlabel("Data", fontsize=12)
    ax.legend(title="Prédios", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    ax.grid(True, linestyle='--', alpha=0.6)

    nome_arquivo = f"{pasta_final}/Sobreposicao_{ano}_{mes:02d}.png"
    fig.savefig(nome_arquivo, bbox_inches="tight", dpi=150)
    
    # Destrói o gráfico da memória
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()
    
    print(f"📈 Gráfico salvo: {nome_arquivo}")

def plotar_correlacao_cruzada(df_multivariado, ano, mes, coluna_alvo, pasta_destino="graficos_cruzados"):
    """
    Gera uma matriz de correlação (Heatmap) entre os prédios.
    """
    pasta_final = os.path.join(pasta_destino, f"correlacao_{coluna_alvo.replace('.', '_')}")
    os.makedirs(pasta_final, exist_ok=True)
    
    dados_mes = df_multivariado[(df_multivariado.index.year == ano) & (df_multivariado.index.month == mes)]
    
    if dados_mes.empty:
        return

    matriz_corr = dados_mes.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matriz_corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"Matriz de Correlação: {coluna_alvo} ({mes:02d}/{ano})", fontsize=14)
    
    nome_arquivo = f"{pasta_final}/Correlacao_{ano}_{mes:02d}.png"
    fig.savefig(nome_arquivo, bbox_inches="tight", dpi=150)
    
    # Destrói o gráfico da memória
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()
    
    print(f"🔥 Matriz salva: {nome_arquivo}")

def processar_lote_cruzado(caminhos_dict, coluna_alvo, calcular_potencia=False):
    """
    Função Mestra para a Análise Cruzada.
    Orquestra o carregamento limpo e plota mês a mês sem explodir a RAM.
    """
    import gc
    import pandas as pd
    
    print(f"\n{'='*60}")
    print(f"🚀 INICIANDO LOTE CRUZADO PARA: {coluna_alvo}")
    print(f"{'='*60}")
    
    # 1. Carrega apenas as colunas leves
    df_campus = carregar_coluna_especifica_todos(caminhos_dict, coluna_alvo, calcular_potencia)
    
    if df_campus.empty:
        print("❌ O DataFrame final está vazio. Verifique os caminhos e colunas.")
        return

    # 2. Descobre quais meses existem na base de dados
    periodos = df_campus.index.to_period("M").unique()
    
    # 3. Varre mês a mês gerando os gráficos
    for periodo in periodos:
        ano = periodo.year
        mes = periodo.month
        
        plotar_series_sobrepostas(df_campus, ano, mes, coluna_alvo)
        plotar_correlacao_cruzada(df_campus, ano, mes, coluna_alvo)
        
    # 4. Limpeza final
    del df_campus
    gc.collect()
    print(f"\n✅ LOTE CRUZADO FINALIZADO PARA {coluna_alvo}!")