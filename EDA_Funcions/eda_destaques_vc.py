import os
import gc
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from EDA_Funcions.eda_graficos_3 import preparar_dados_temporais

COLUNAS_VC_PADRAO = [
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
]

ROTULOS_LEGENDA = {
    "voltage.phase.a": "Tensão Fase A",
    "voltage.phase.b": "Tensão Fase B",
    "voltage.phase.c": "Tensão Fase C",
    "current.phase.a": "Corrente Fase A",
    "current.phase.b": "Corrente Fase B",
    "current.phase.c": "Corrente Fase C",
}


def plotar_dia_destaque_vc(
    df,
    data_str,
    nome_predio,
    nome_arquivo_saida,
    colunas=None,
    pasta_destino="Destaques Tensão e Corrente Diária",
):
    """
    Plota as 3 fases de Tensão (Azul - eixo esquerdo com escala dinâmica)
    e as 3 fases de Corrente (Amarelo Ouro - eixo direito partindo do 0)
    para um único dia específico, salvando em 300 DPI para o Overleaf.
    """
    if colunas is None:
        colunas = COLUNAS_VC_PADRAO

    os.makedirs(pasta_destino, exist_ok=True)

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

    tem_dados = any(
        col in df_dia.columns and not df_dia[col].dropna().empty for col in colunas
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.set_xlim([inicio_dia, fim_dia])
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
    ax.set_xlabel("Horário", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)

    fig.suptitle(
        f"Tensão e Corrente Trifásicas — {nome_predio} | {data_br} ({nome_dia})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    if not tem_dados:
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
        ax.set_ylabel("Tensão (V)", color="#1f77b4", fontsize=11, fontweight="bold")
        print(f"  ⚠️ Aviso: Sem dados em {data_br} para {nome_predio}.")
    else:
        # Escala dinâmica diária para Tensão (zoom nos detalhes e afundamentos)
        max_tensao = -float("inf")
        min_tensao = float("inf")
        max_corrente = 0.0
        tem_tensao = False

        for col in colunas:
            if col in df_dia.columns:
                serie_valida = df_dia[col].dropna()
                if not serie_valida.empty:
                    if "voltage" in col.lower():
                        max_tensao = max(max_tensao, serie_valida.max())
                        min_tensao = min(min_tensao, serie_valida.min())
                        tem_tensao = True
                    elif "current" in col.lower():
                        max_corrente = max(max_corrente, serie_valida.max())

        if tem_tensao:
            margem_v = (
                (max_tensao - min_tensao) * 0.05 if max_tensao != min_tensao else 10
            )
            limite_inf_v = max(0, min_tensao - margem_v)
            limite_sup_v = max_tensao + margem_v
        else:
            limite_inf_v, limite_sup_v = 0, 250

        limite_sup_c = max_corrente * 1.1 if max_corrente > 0 else 50

        ax.set_ylim(bottom=limite_inf_v, top=limite_sup_v)
        ax2 = ax.twinx()
        ax2.set_ylim(bottom=0, top=limite_sup_c)

        linhas_legenda = []
        labels_legenda = []

        for col in colunas:
            if col not in df_dia.columns:
                continue

            if "voltage" in col.lower():
                cor = "#1f77b4"
                eixo = ax
            elif "current" in col.lower():
                cor = "#d4ac0d"
                eixo = ax2
            else:
                cor = "#2ca02c"
                eixo = ax

            if ".a" in col.lower():
                estilo = "-"
            elif ".b" in col.lower():
                estilo = "--"
            elif ".c" in col.lower():
                estilo = ":"
            else:
                estilo = "-"

            linha = eixo.plot(
                df_dia.index,
                df_dia[col],
                color=cor,
                linestyle=estilo,
                linewidth=1.6,
                label=ROTULOS_LEGENDA.get(col, col),
            )
            linhas_legenda.append(linha[0])
            labels_legenda.append(ROTULOS_LEGENDA.get(col, col))

        # Eixo esquerdo (Tensão)
        ax.set_ylabel("Tensão (V)", color="#1f77b4", fontsize=11, fontweight="bold")
        ax.tick_params(axis="y", labelcolor="#1f77b4", labelsize=10)
        ax.tick_params(axis="x", labelsize=10)

        # Eixo direito (Corrente)
        ax2.set_ylabel("Corrente (A)", color="#d4ac0d", fontsize=11, fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#d4ac0d", labelsize=10)

        if linhas_legenda:
            fig.legend(
                linhas_legenda,
                labels_legenda,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.96),
                ncol=3,
                fontsize=10,
                frameon=False,
            )

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    caminho_saida = os.path.join(pasta_destino, nome_arquivo_saida)
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=300)

    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()

    print(f"  ✅ Salvo: {caminho_saida}")


def gerar_destaques_diarios_vc(
    caminhos_dict,
    destaques_por_predio,
    colunas=None,
    coluna_tempo="timestamp_leitura_anterior",
    pasta_destino="Destaques Tensão e Corrente Diária",
):
    """
    Orquestra a geração dos destaques trifásicos em lote (1 prédio por vez na RAM).
    """
    if colunas is None:
        colunas = COLUNAS_VC_PADRAO

    colunas_necessarias = set([coluna_tempo] + list(colunas))
    total_gerado = 0

    for predio, lista_dias in destaques_por_predio.items():
        caminho_csv = caminhos_dict.get(predio)
        if not caminho_csv or not os.path.exists(caminho_csv):
            print(f"\n❌ Arquivo não encontrado para {predio}: {caminho_csv}")
            continue

        print(f"\n{'='*60}")
        print(f"🚀 Carregando {predio} ({len(lista_dias)} destaques de Tensão/Corrente)")
        print(f"{'='*60}")

        try:
            # Lê apenas o timestamp e as 6 colunas necessárias para poupar RAM
            df = pd.read_csv(
                caminho_csv,
                usecols=lambda c: c in colunas_necessarias,
                low_memory=False,
            )

            df = preparar_dados_temporais(df, coluna_tempo=coluna_tempo)
            df = df.sort_index()

            for data_str, nome_arquivo in lista_dias:
                plotar_dia_destaque_vc(
                    df=df,
                    data_str=data_str,
                    nome_predio=predio,
                    nome_arquivo_saida=nome_arquivo,
                    colunas=colunas,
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