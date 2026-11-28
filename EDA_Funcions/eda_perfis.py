%%writefile EDA_Funcions/eda_perfis.py
import os
import gc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from EDA_Funcions.eda_utils import calcular_potencia_ativa_total
from EDA_Funcions.eda_graficos_3 import preparar_dados_temporais

def classificar_periodo(df):
    """
    Classifica cada linha do DataFrame com base no calendário acadêmico da UFMA
    (anos de 2025 e 2026): L (Letivo), F (Férias/Recesso), P (Feriado/Ponto Facultativo) ou S (Fim de Semana).
    """
    df_class = df.copy()

    # 1. Mapeamento de Feriados e Pontos Facultativos (2025 e 2026)
    feriados = pd.to_datetime([
        # 2025
        '2025-04-17', '2025-04-18', '2025-04-21', '2025-05-01',
        '2025-06-19', '2025-06-20', '2025-06-30', '2025-07-28',
        '2025-10-28', '2025-11-20', '2025-12-08', '2025-12-24',
        '2025-12-25', '2025-12-31', 
        # 2026
        '2026-01-01', '2026-04-03', '2026-04-20', '2026-04-21', 
        '2026-05-01', '2026-06-04', '2026-06-05', '2026-06-29', 
        '2026-09-07', '2026-09-08', '2026-10-12', '2026-10-28', 
        '2026-11-02', '2026-11-20', '2026-12-08'
    ]).date

    # 2. Intervalos de Férias e Recessos Docentes (2025 e 2026)
    ferias_ranges = [
        # 2025
        ('2025-01-02', '2025-01-03'),
        ('2025-03-10', '2025-04-08'),
        ('2025-08-11', '2025-09-09'),
        ('2025-12-22', '2026-01-03'),
        # 2026
        ('2026-01-26', '2026-03-01'),
        ('2026-07-20', '2026-08-09'),
        ('2026-12-21', '2027-01-02')
    ]

    # 3. Períodos Letivos Regulares (2025 e 2026)
    letivo_ranges = [
        # 2025
        ('2025-04-09', '2025-08-09'),
        ('2025-09-15', '2026-01-23'),
        # 2026
        ('2026-03-16', '2026-07-18'),
        ('2026-08-17', '2026-12-19')
    ]

    df_class['perfil_dia'] = 'O' # O = Outros (planejamento, janelas sem aula)
    datas_index = df_class.index.date

    # Aplica Período Letivo (L)
    mask_letivo = np.zeros(len(df_class), dtype=bool)
    for inicio, fim in letivo_ranges:
        mask_letivo |= (df_class.index >= pd.Timestamp(inicio)) & (df_class.index <= pd.Timestamp(fim) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    df_class.loc[mask_letivo, 'perfil_dia'] = 'L'

    # Aplica Férias (F)
    mask_ferias = np.zeros(len(df_class), dtype=bool)
    for inicio, fim in ferias_ranges:
        mask_ferias |= (df_class.index >= pd.Timestamp(inicio)) & (df_class.index <= pd.Timestamp(fim) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    df_class.loc[mask_ferias, 'perfil_dia'] = 'F'

    # Aplica Fim de Semana (S)
    df_class.loc[df_class.index.dayofweek.isin([5, 6]), 'perfil_dia'] = 'S'

    # Aplica Feriados (P)
    mask_feriados = np.isin(datas_index, feriados)
    df_class.loc[mask_feriados, 'perfil_dia'] = 'P'

    return df_class

def plotar_perfil_operacional(df, coluna, pasta_base="graficos_perfis", nome_medidor="medidor"):
    """Agrupa os dados por hora e perfil, e desenha o gráfico de assinaturas."""
    df['hora'] = df.index.hour
    perfil_horario = df.groupby(['perfil_dia', 'hora'])[coluna].mean().unstack(level=0)

    nome_pasta_var = coluna.replace(".", "_")
    pasta_destino = os.path.join(pasta_base, f"perfil_operacional_{nome_pasta_var}")
    os.makedirs(pasta_destino, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    estilos = {
        'L': {'color': 'black', 'label': "Período Letivo (Dias Úteis)", 'lw': 2.5, 'ls': '-'},
        'F': {'color': 'green', 'label': "Férias / Recesso", 'lw': 2, 'ls': '-'},
        'P': {'color': 'red', 'label': "Feriado / Ponto Facultativo", 'lw': 2, 'ls': '--'},
        'S': {'color': 'lightblue', 'label': "Fim de Semana", 'lw': 2, 'ls': '-'}
    }

    for perfil in estilos.keys():
        if perfil in perfil_horario.columns:
            ax.plot(perfil_horario.index, perfil_horario[perfil],
                    color=estilos[perfil]['color'], label=estilos[perfil]['label'],
                    linewidth=estilos[perfil]['lw'], linestyle=estilos[perfil]['ls'])

    ax.set_title(f"Perfil Operacional Horário (2025/2026): {coluna}\nPrédio: {nome_medidor}", fontsize=16, fontweight='bold')
    ax.set_xlabel("Hora do Dia", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Média ({coluna})", fontsize=12, fontweight='bold')

    ax.set_xticks(range(0, 24))
    ax.set_xlim(0, 23)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11, frameon=False)

    plt.tight_layout()
    nome_arquivo = f"{pasta_destino}/Perfil_{nome_medidor}.png"
    fig.savefig(nome_arquivo, bbox_inches="tight", dpi=150)
    
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()

def processar_lote_perfis(lista_caminhos, coluna_alvo, calcular_potencia=False):
    """Função Mestra para orquestrar a geração dos perfis em lote."""
    for caminho_arquivo in lista_caminhos:
        nome_medidor = os.path.basename(caminho_arquivo).replace(".csv", "")
        print(f"\n🚀 Extraindo Perfil Operacional: {nome_medidor}")

        try:
            df = pd.read_csv(caminho_arquivo, low_memory=False)

            if calcular_potencia:
                df = calcular_potencia_ativa_total(df)

            df = preparar_dados_temporais(df, coluna_tempo="timestamp_leitura_anterior")
            df = classificar_periodo(df)
            
            plotar_perfil_operacional(df, coluna=coluna_alvo, nome_medidor=nome_medidor)
            print(f"✅ Gráfico salvo com sucesso!")

        except Exception as e:
            print(f"❌ Erro ao processar {nome_medidor}: {e}")

        finally:
            if 'df' in locals():
                del df
            gc.collect()
            
    print("\n🎉 LOTE DE PERFIS OPERACIONAIS FINALIZADO!")