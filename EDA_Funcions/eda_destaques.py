import os
import gc
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from EDA_Funcions.eda_utils import calcular_potencia_ativa_total
from EDA_Funcions.eda_graficos_3 import preparar_dados_temporais


def plotar_dia_destaque(
    df,
    data_str,
    nome_predio,
    nome_arquivo_saida,
    coluna="active_power.total",
    pasta_destino="Destaques Potência Ativa Diária",
):
    """
    Plota a curva de carga diária (00h às 23h59) de um único dia específico
    e salva com o nome exato solicitado para uso no Overleaf.
    """
    os.makedirs(pasta_destino, exist_ok=True)

    # Converte DD/MM/YYYY para YYYY-MM-DD se necessário
    data_dt = pd.to_datetime(data_str, dayfirst=True)
    data_iso = data_dt.strftime("%Y-%m-%d")
    data_br = data_dt.strftime("%d/%m/%Y")

    dias_pt = [
        "Segunda-feira",
        "Terça-feira",
        "Quarta-feira",
        "Quinta-feira",
        "Sexta-feira",
        "Sábado",
        "Domingo",
    ]
    nome_dia = dias_pt[data_dt.weekday()]

    inicio_dia = pd.Timestamp(f"{data_iso} 00:00:00")
    fim_dia = pd.Timestamp(f"{data_iso} 23:59:59")

    try:
        df_dia = df.loc[data_iso].sort_index()
    except KeyError:
        df_dia = pd.DataFrame()

    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.set_xlim([inicio_dia, fim_dia])
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))

    ax.set_title(
        f"Potência Ativa Total — {nome_predio} | {data_br} ({nome_dia})",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Horário", fontsize=11, fontweight="bold")
    ax.set_ylabel("Potência Ativa Total (kW)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)

    if df_dia.empty or coluna not in df_dia.columns or df_dia[coluna].dropna().empty:
        ax.text(
            0.5,
            0.5,
            "Sem dados disponíveis para esta data",
            ha="center",
            va="center",
            alpha=0.5,
            fontsize=12,
            transform=ax.transAxes,
        )
        print(f"  ⚠️ Aviso: Sem dados em {data_br} para {nome_predio}.")
    else:
        serie = df_dia[coluna].dropna()
        ax.plot(serie.index, serie.values, color="#2ca02c", linewidth=2)

        # Destaca a linha de 0 kW caso haja fluxo reverso (solar) ou spike negativo
        if serie.min() < 0:
            ax.axhline(0, color="#d62728", linestyle=":", linewidth=1.3, alpha=0.8)

    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)

    plt.tight_layout()
    caminho_saida = os.path.join(pasta_destino, nome_arquivo_saida)
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=300)

    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()

    print(f"  ✅ Salvo: {caminho_saida}")


def gerar_destaques_diarios(
    caminhos_dict,
    destaques_por_predio,
    coluna="active_power.total",
    calcular_potencia=True,
    pasta_destino="Destaques Potência Ativa Diária",
):
    """
    Orquestra a geração das figuras em lote (1 prédio na memória por vez).
    """
    total_gerado = 0

    for predio, lista_dias in destaques_por_predio.items():
        caminho_csv = caminhos_dict.get(predio)
        if not caminho_csv or not os.path.exists(caminho_csv):
            print(f"\n❌ Arquivo não encontrado para {predio}: {caminho_csv}")
            continue

        print(f"\n{'='*55}")
        print(f"🚀 Carregando {predio} ({len(lista_dias)} destaques)")
        print(f"{'='*55}")

        try:
            df = pd.read_csv(caminho_csv, low_memory=False)

            if calcular_potencia:
                df = calcular_potencia_ativa_total(df)

            df = preparar_dados_temporais(df, coluna_tempo="timestamp_leitura_anterior")
            df = df.sort_index()

            for data_str, nome_arquivo in lista_dias:
                plotar_dia_destaque(
                    df=df,
                    data_str=data_str,
                    nome_predio=predio,
                    nome_arquivo_saida=nome_arquivo,
                    coluna=coluna,
                    pasta_destino=pasta_destino,
                )
                total_gerado += 1

        except Exception as e:
            print(f"❌ Erro ao processar {predio}: {e}")

        finally:
            if "df" in locals():
                del df
            gc.collect()
            print(f"🧹 Memória de {predio} liberada.")

    print(f"\n🎉 CONCLUÍDO! {total_gerado} imagens salvas em '{pasta_destino}/'.")

    