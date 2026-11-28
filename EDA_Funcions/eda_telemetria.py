import os
import gc
import warnings
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from EDA_Funcions.eda_utils import calcular_potencia_ativa_total

warnings.filterwarnings("ignore", category=UserWarning)

COLUNAS_TELEMETRIA = [
    "device.id",
    "device.timestamp",
    "device.uptime",
    "item_name",
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
    "active_power.phase.a",
    "active_power.phase.b",
    "active_power.phase.c",
    "active_power.total",
    "lastgasp",
    "flag_inatividade",
    "timestamp_leitura_anterior",
    "minutos_desde_ultima_leitura",
    "horas_inativo",
    "network.rssi.value",
]


def _converter_para_datetime(serie, fuso_local="America/Fortaleza"):
    """
    Converte Unix timestamp (segundos ou milissegundos) ou string ISO
    para datetime naive no horário local (UTC-3), preservando NaNs.
    """
    if pd.api.types.is_datetime64_any_dtype(serie):
        dt = serie
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_convert(fuso_local).dt.tz_localize(None)
        return dt

    numerico = pd.to_numeric(serie, errors="coerce")
    if numerico.notna().mean() > 0.5:
        mediana = numerico.dropna().median()
        unidade = "ms" if mediana > 1e11 else "s"
        dt = pd.to_datetime(numerico, unit=unidade, errors="coerce", utc=True)
        return dt.dt.tz_convert(fuso_local).dt.tz_localize(None)

    dt = pd.to_datetime(serie, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(fuso_local).dt.tz_localize(None)
    return dt


def preparar_dados_telemetria(df, fuso_local="America/Fortaleza"):
    """
    Converte device.timestamp e timestamp_leitura_anterior para datetime,
    ordena por device.id e device.timestamp e mantém linhas com NaN.
    """
    df_prep = df.copy()

    if "device.timestamp" not in df_prep.columns:
        raise ValueError("Coluna obrigatória 'device.timestamp' não encontrada no CSV.")

    df_prep["device.timestamp"] = _converter_para_datetime(
        df_prep["device.timestamp"], fuso_local=fuso_local
    )

    if "timestamp_leitura_anterior" in df_prep.columns:
        df_prep["timestamp_leitura_anterior"] = _converter_para_datetime(
            df_prep["timestamp_leitura_anterior"], fuso_local=fuso_local
        )

    df_prep = df_prep.dropna(subset=["device.timestamp"])

    chaves_ordenacao = [
        c for c in ["device.id", "device.timestamp"] if c in df_prep.columns
    ]
    df_prep = df_prep.sort_values(chaves_ordenacao).reset_index(drop=True)
    return df_prep


def _obter_rotulo_predio(df, nome_sigla, usar_apenas_sigla=False):
    """
    Usa 'item_name' (nunca location_description) ou a sigla curta (CCET, BIO, etc.).
    """
    if usar_apenas_sigla:
        return nome_sigla

    if "item_name" in df.columns:
        validos = df["item_name"].dropna().astype(str).str.strip()
        validos = validos[validos != ""]
        if not validos.empty:
            return validos.mode().iloc[0]

    return nome_sigla


def _nome_seguro(texto):
    """Sanitiza texto para nome de arquivo seguro no Linux/Overleaf."""
    return "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in str(texto)
    ).strip("_")


def _pintar_quedas_sistema(ax, quedas_sistema, inicio_visivel, fim_visivel):
    """
    Pinta com faixa vermelha semitransparente as quedas globais do GreenMonitoring
    dentro da janela visível do gráfico.
    """
    if not quedas_sistema:
        return False

    rotulo_adicionado = False
    for q_ini, q_fim in quedas_sistema:
        if q_fim < inicio_visivel or q_ini > fim_visivel:
            continue
        ini_clip = max(q_ini, inicio_visivel)
        fim_clip = min(q_fim, fim_visivel)
        ax.axvspan(
            ini_clip,
            fim_clip,
            color="#d62728",
            alpha=0.25,
            zorder=1,
            label="Queda do sistema GreenMonitoring" if not rotulo_adicionado else None,
        )
        rotulo_adicionado = True
    return rotulo_adicionado


def _detectar_quedas_globais(df_contagem_15min, min_duracao_min=30):
    """
    Identifica janelas contínuas em que TODOS os prédios tiveram 0 leituras elétricas
    simultaneamente (queda global do sistema GreenMonitoring).
    """
    if df_contagem_15min.empty:
        return []

    total_campus = df_contagem_15min.sum(axis=1)
    indices_ativos = total_campus[total_campus > 0].index
    if indices_ativos.empty:
        return []

    total_campus = total_campus.loc[indices_ativos.min() : indices_ativos.max()]
    zerado = total_campus == 0

    quedas = []
    em_queda = False
    inicio_queda = None
    passo = pd.Timedelta(minutes=15)

    for ts, eh_zero in zerado.items():
        if eh_zero and not em_queda:
            em_queda = True
            inicio_queda = ts
        elif not eh_zero and em_queda:
            fim_queda = ts
            duracao_min = (fim_queda - inicio_queda).total_seconds() / 60.0
            if duracao_min >= min_duracao_min:
                quedas.append((inicio_queda, fim_queda))
            em_queda = False

    if em_queda and inicio_queda is not None:
        fim_queda = zerado.index[-1] + passo
        if (fim_queda - inicio_queda).total_seconds() / 60.0 >= min_duracao_min:
            quedas.append((inicio_queda, fim_queda))

    return quedas


# ==============================================================================
# GRÁFICO 1: "DENTE DE SERRA" DO device.uptime
# ==============================================================================
def plotar_uptime_dente_de_serra(
    df,
    nome_predio,
    quedas_sistema=None,
    unidade="dias",
    pasta_destino="graficos_telemetria/01_uptime_dente_de_serra",
    dpi=300,
):
    if "device.uptime" not in df.columns:
        print(f"  ⚠️ [{nome_predio}] Coluna 'device.uptime' ausente. Gráfico 1 ignorado.")
        return

    os.makedirs(pasta_destino, exist_ok=True)
    df_up = df.dropna(subset=["device.uptime"]).copy()
    if df_up.empty:
        return

    divisor = 86400.0 if unidade == "dias" else 3600.0
    rotulo_y = (
        "Uptime do Dispositivo (dias)"
        if unidade == "dias"
        else "Uptime do Dispositivo (horas)"
    )

    df_up["uptime_conv"] = pd.to_numeric(df_up["device.uptime"], errors="coerce") / divisor
    df_up = df_up.dropna(subset=["uptime_conv"])

    if "device.id" in df_up.columns:
        df_up["reset"] = df_up.groupby("device.id")["uptime_conv"].diff() < 0
    else:
        df_up["reset"] = df_up["uptime_conv"].diff() < 0

    resets = df_up[df_up["reset"]]
    inicio_vis = df_up["device.timestamp"].min()
    fim_vis = df_up["device.timestamp"].max()

    fig, ax = plt.subplots(figsize=(14, 5))

    _pintar_quedas_sistema(ax, quedas_sistema, inicio_vis, fim_vis)

    ax.plot(
        df_up["device.timestamp"],
        df_up["uptime_conv"],
        color="#1f77b4",
        linewidth=1.3,
        label="Uptime",
        zorder=2,
    )

    if not resets.empty:
        ax.scatter(
            resets["device.timestamp"],
            resets["uptime_conv"],
            color="#d62728",
            s=32,
            zorder=4,
            label=f"Reinicialização / Queda ({len(resets)} eventos)",
        )

    ax.set_title(
        f"Gráfico Dente de Serra (device.uptime) — {nome_predio}",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Data / Hora (device.timestamp)", fontsize=11, fontweight="bold")
    ax.set_ylabel(rotulo_y, fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    fig.autofmt_xdate()

    plt.tight_layout()
    caminho_saida = os.path.join(pasta_destino, f"Uptime_{_nome_seguro(nome_predio)}.png")
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    del fig, df_up, resets
    gc.collect()
    print(f"  ✅ Gráfico 1 (Uptime) salvo: {caminho_saida}")


# ==============================================================================
# GRÁFICO 2: TENSÃO + CORRENTE TRIFÁSICAS OU POTÊNCIA ATIVA TOTAL + EVENTOS
# ==============================================================================
def plotar_serie_eletrica_eventos(
    df,
    nome_predio,
    modo="tensao_corrente",
    quedas_sistema=None,
    data_dia=None,
    pasta_destino="graficos_telemetria/02_eletrico_lastgasp_inatividade",
    dpi=300,
):
    """
    - modo='tensao_corrente' (ou 'tensao'): plota as 3 fases de Tensão (eixo esq, azul, escala dinâmica)
      e as 3 fases de Corrente (eixo dir, amarelo ouro, partindo de 0) no mesmo gráfico.
    - modo='potencia': plota a Potência Ativa Total (soma das 3 fases: active_power.total).
    Sobrepõe linhas tracejadas vermelhas (lastgasp), faixas laranja (flag_inatividade == 1)
    e faixas vermelhas (queda global do GreenMonitoring).
    """
    if modo not in ("tensao_corrente", "tensao", "potencia"):
        raise ValueError("Parâmetro 'modo' deve ser 'tensao_corrente' ou 'potencia'.")

    eh_vc = modo in ("tensao_corrente", "tensao")

    if "voltage.phase.a" not in df.columns:
        print(f"  ⚠️ [{nome_predio}] Coluna 'voltage.phase.a' ausente. Gráfico 2 ({modo}) ignorado.")
        return

    os.makedirs(pasta_destino, exist_ok=True)

    if data_dia is not None:
        dia_dt = pd.to_datetime(data_dia)
        inicio_vis = pd.Timestamp(f"{dia_dt.strftime('%Y-%m-%d')} 00:00:00")
        fim_vis = pd.Timestamp(f"{dia_dt.strftime('%Y-%m-%d')} 23:59:59")
        df_janela = df[
            (df["device.timestamp"] >= inicio_vis)
            & (df["device.timestamp"] <= fim_vis)
        ]
    else:
        df_janela = df
        inicio_vis = df["device.timestamp"].min()
        fim_vis = df["device.timestamp"].max()

    df_eletrico = df_janela[df_janela["voltage.phase.a"].notna()]

    fig, ax = plt.subplots(figsize=(14, 5.4))
    ax2 = None

    # Camada 0: Queda global do sistema GreenMonitoring (FAIXA VERMELHA)
    _pintar_quedas_sistema(ax, quedas_sistema, inicio_vis, fim_vis)

    # Camada 2: Inatividade local (flag_inatividade == 1)
    if (
        "flag_inatividade" in df.columns
        and "timestamp_leitura_anterior" in df.columns
    ):
        df_inat = df[df["flag_inatividade"] == 1].dropna(
            subset=["timestamp_leitura_anterior", "device.timestamp"]
        )
        df_inat = df_inat[
            (df_inat["device.timestamp"] >= inicio_vis)
            & (df_inat["timestamp_leitura_anterior"] <= fim_vis)
        ]
        rotulo_inat = False
        for ini_i, fim_i in zip(
            df_inat["timestamp_leitura_anterior"], df_inat["device.timestamp"]
        ):
            if fim_i <= ini_i:
                continue
            ax.axvspan(
                max(ini_i, inicio_vis),
                min(fim_i, fim_vis),
                color="#ff9800",
                alpha=0.22,
                zorder=1,
                label="Inatividade local (flag_inatividade = 1)"
                if not rotulo_inat
                else None,
            )
            rotulo_inat = True

    # Linhas elétricas
    if eh_vc:
        titulo_var = "Tensão e Corrente Trifásicas"
        prefixo_arquivo = "tensao_corrente"
        cols_tensao = ["voltage.phase.a", "voltage.phase.b", "voltage.phase.c"]
        cols_corrente = ["current.phase.a", "current.phase.b", "current.phase.c"]
        estilos_fases = ["-", "--", ":"]
        nomes_fases = ["Fase A", "Fase B", "Fase C"]

        if not df_eletrico.empty:
            # Escala dinâmica para tensão (zoom nos detalhes) e escala a partir do 0 para corrente
            max_v, min_v = -float("inf"), float("inf")
            tem_v = False
            for col in cols_tensao:
                if col in df_eletrico.columns:
                    s_v = pd.to_numeric(df_eletrico[col], errors="coerce").dropna()
                    if not s_v.empty:
                        max_v = max(max_v, float(s_v.max()))
                        min_v = min(min_v, float(s_v.min()))
                        tem_v = True

            max_c = 0.0
            tem_c = False
            for col in cols_corrente:
                if col in df_eletrico.columns:
                    s_c = pd.to_numeric(df_eletrico[col], errors="coerce").dropna()
                    if not s_c.empty:
                        max_c = max(max_c, float(s_c.max()))
                        tem_c = True

            if tem_v:
                margem_v = (max_v - min_v) * 0.05 if max_v != min_v else 10.0
                ax.set_ylim(bottom=max(0.0, min_v - margem_v), top=max_v + margem_v)

            # Plota as 3 fases de Tensão no eixo esquerdo (Azul)
            for col, ls, fase in zip(cols_tensao, estilos_fases, nomes_fases):
                if col in df_eletrico.columns:
                    ax.plot(
                        df_eletrico["device.timestamp"],
                        pd.to_numeric(df_eletrico[col], errors="coerce"),
                        color="#1f77b4",
                        linestyle=ls,
                        linewidth=1.4,
                        label=f"Tensão {fase}",
                        zorder=3,
                    )

            # Plota as 3 fases de Corrente no eixo direito (Amarelo Ouro)
            if tem_c:
                ax2 = ax.twinx()
                ax2.set_ylim(bottom=0.0, top=max_c * 1.1 if max_c > 0 else 50.0)
                for col, ls, fase in zip(cols_corrente, estilos_fases, nomes_fases):
                    if col in df_eletrico.columns:
                        ax2.plot(
                            df_eletrico["device.timestamp"],
                            pd.to_numeric(df_eletrico[col], errors="coerce"),
                            color="#d4ac0d",
                            linestyle=ls,
                            linewidth=1.4,
                            label=f"Corrente {fase}",
                            zorder=3,
                        )
                ax2.set_ylabel("Corrente (A)", color="#d4ac0d", fontsize=11, fontweight="bold")
                ax2.tick_params(axis="y", labelcolor="#d4ac0d")
        else:
            ax.text(
                0.5,
                0.5,
                "Sem leituras elétricas nesta data",
                ha="center",
                va="center",
                alpha=0.5,
                fontsize=12,
                transform=ax.transAxes,
            )

        ax.set_ylabel("Tensão (V)", color="#1f77b4", fontsize=11, fontweight="bold")
        ax.tick_params(axis="y", labelcolor="#1f77b4")
    else:
        titulo_var = "Potência Ativa Total"
        prefixo_arquivo = "potencia_ativa"
        serie_pot = (
            df_eletrico.dropna(subset=["active_power.total"])
            if "active_power.total" in df_eletrico.columns
            else pd.DataFrame()
        )
        if not serie_pot.empty:
            ax.plot(
                serie_pot["device.timestamp"],
                serie_pot["active_power.total"],
                color="#2ca02c",
                linewidth=1.7,
                label="Potência Ativa Total (Soma A+B+C)",
                zorder=3,
            )
            if serie_pot["active_power.total"].min() < 0:
                ax.axhline(0, color="#555555", linestyle=":", linewidth=1.2, alpha=0.8)
        else:
            ax.text(
                0.5,
                0.5,
                "Sem leituras de potência ativa nesta data",
                ha="center",
                va="center",
                alpha=0.5,
                fontsize=12,
                transform=ax.transAxes,
            )

        ax.set_ylabel("Potência Ativa Total (kW)", fontsize=11, fontweight="bold")

    # Camada 1: Linhas verticais tracejadas vermelhas para lastgasp (sempre no topo)
    eixo_topo = ax2 if ax2 is not None else ax
    if "lastgasp" in df_janela.columns:
        df_lg = df_janela[df_janela["lastgasp"].notna()]
        rotulo_lg = False
        for ts_lg in df_lg["device.timestamp"].unique():
            eixo_topo.axvline(
                ts_lg,
                color="#b71c1c",
                linestyle="--",
                linewidth=1.5,
                zorder=6,
                label="Last Gasp" if not rotulo_lg else None,
            )
            rotulo_lg = True

    if data_dia is not None:
        ax.set_xlim([inicio_vis, fim_vis])
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
        sufixo_titulo = f" | Dia {pd.to_datetime(data_dia).strftime('%d/%m/%Y')} (00h–23h59)"
        nome_arquivo = f"{_nome_seguro(nome_predio)}_{prefixo_arquivo}_{pd.to_datetime(data_dia).strftime('%Y_%m_%d')}.png"
    else:
        fig.autofmt_xdate()
        sufixo_titulo = " (Visão Macro)"
        nome_arquivo = f"{_nome_seguro(nome_predio)}_{prefixo_arquivo}_macro.png"

    ax.set_title(
        f"{titulo_var} + Last Gasp e Inatividade — {nome_predio}{sufixo_titulo}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Horário (device.timestamp)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)

    # Unifica legendas de ax (esquerda) e ax2 (direita) sem sobrepor o gráfico
    h1, l1 = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = h1 + h2, l1 + l2
    else:
        handles, labels = h1, l1

    if handles:
        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=3,
            frameon=False,
            fontsize=9.5,
        )

    plt.tight_layout()
    caminho_saida = os.path.join(pasta_destino, nome_arquivo)
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()
    print(f"  ✅ Gráfico 2 ({prefixo_arquivo}) salvo: {caminho_saida}")


# ==============================================================================
# GRÁFICO 3: EIXO DUPLO — GAPS DE LEITURA (> 5 min) vs. SINAL DE REDE (RSSI)
# ==============================================================================
def plotar_gaps_vs_rssi(
    df,
    nome_predio,
    quedas_sistema=None,
    limiar_gap_min=5.0,
    limiar_rssi_dbm=-85.0,
    data_dia=None,
    pasta_destino="graficos_telemetria/03_gaps_vs_rssi",
    dpi=300,
):
    os.makedirs(pasta_destino, exist_ok=True)
    df_trab = df.copy()

    if "minutos_desde_ultima_leitura" not in df_trab.columns:
        if "device.id" in df_trab.columns:
            df_trab["minutos_desde_ultima_leitura"] = (
                df_trab.groupby("device.id")["device.timestamp"].diff().dt.total_seconds()
                / 60.0
            )
        else:
            df_trab["minutos_desde_ultima_leitura"] = (
                df_trab["device.timestamp"].diff().dt.total_seconds() / 60.0
            )

    if data_dia is not None:
        dia_dt = pd.to_datetime(data_dia)
        inicio_vis = pd.Timestamp(f"{dia_dt.strftime('%Y-%m-%d')} 00:00:00")
        fim_vis = pd.Timestamp(f"{dia_dt.strftime('%Y-%m-%d')} 23:59:59")
        df_janela = df_trab[
            (df_trab["device.timestamp"] >= inicio_vis)
            & (df_trab["device.timestamp"] <= fim_vis)
        ]
    else:
        df_janela = df_trab
        inicio_vis = df_trab["device.timestamp"].min()
        fim_vis = df_trab["device.timestamp"].max()

    df_gaps = df_janela[
        pd.to_numeric(df_janela["minutos_desde_ultima_leitura"], errors="coerce")
        > limiar_gap_min
    ]
    df_rssi = (
        df_janela[df_janela["network.rssi.value"].notna()]
        if "network.rssi.value" in df_janela.columns
        else pd.DataFrame()
    )

    if df_gaps.empty and df_rssi.empty:
        del df_trab
        return

    fig, ax1 = plt.subplots(figsize=(14, 5.2))
    ax2 = ax1.twinx()

    _pintar_quedas_sistema(ax1, quedas_sistema, inicio_vis, fim_vis)

    if not df_gaps.empty:
        ax1.vlines(
            df_gaps["device.timestamp"],
            ymin=0,
            ymax=df_gaps["minutos_desde_ultima_leitura"],
            color="#e65100",
            linewidth=1.6,
            alpha=0.85,
            label=f"Gap de leitura (> {limiar_gap_min:g} min)",
            zorder=3,
        )
        ax1.scatter(
            df_gaps["device.timestamp"],
            df_gaps["minutos_desde_ultima_leitura"],
            color="#e65100",
            s=18,
            zorder=4,
        )

    ax1.set_ylabel(
        "Minutos desde a última leitura (min)",
        color="#e65100",
        fontsize=11,
        fontweight="bold",
    )
    ax1.tick_params(axis="y", labelcolor="#e65100")
    ax1.set_ylim(bottom=0)

    if not df_rssi.empty:
        ax2.plot(
            df_rssi["device.timestamp"],
            df_rssi["network.rssi.value"],
            color="#1565c0",
            marker="o",
            markersize=3,
            linewidth=1.1,
            alpha=0.85,
            label="Sinal de rede RSSI (dBm)",
            zorder=4,
        )

    ax2.axhline(
        limiar_rssi_dbm,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Limiar sinal fraco ({limiar_rssi_dbm:g} dBm)",
        zorder=5,
    )
    ax2.set_ylabel("RSSI (dBm)", color="#1565c0", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#1565c0")

    if data_dia is not None:
        ax1.set_xlim([inicio_vis, fim_vis])
        ax1.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2)))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
        sufixo_titulo = f" | Dia {pd.to_datetime(data_dia).strftime('%d/%m/%Y')} (00h–23h59)"
        nome_arquivo = f"{_nome_seguro(nome_predio)}_gaps_rssi_{pd.to_datetime(data_dia).strftime('%Y_%m_%d')}.png"
    else:
        fig.autofmt_xdate()
        sufixo_titulo = " (Visão Macro)"
        nome_arquivo = f"{_nome_seguro(nome_predio)}_gaps_rssi_macro.png"

    ax1.set_title(
        f"Gaps de Comunicação vs. Sinal de Rede (RSSI) — {nome_predio}{sufixo_titulo}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.set_xlabel("Data / Hora (device.timestamp)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    plt.tight_layout()
    caminho_saida = os.path.join(pasta_destino, nome_arquivo)
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    del fig, df_trab
    gc.collect()
    print(f"  ✅ Gráfico 3 (Gaps vs RSSI) salvo: {caminho_saida}")


# ==============================================================================
# GRÁFICO 4: HEATMAPS MULTI-PRÉDIO (EIXO X LIMPO + ESCALA 0–24h + HORÁRIO ANOTADO)
# ==============================================================================
def plotar_heatmap_disponibilidade(
    matriz,
    titulo,
    nome_arquivo,
    rotulo_barra="Leituras elétricas",
    modo="contagem",
    eh_horario=False,
    max_ticks_x=18,
    pasta_destino="graficos_telemetria/04_heatmap_disponibilidade",
    dpi=300,
):
    if matriz.empty:
        return

    os.makedirs(pasta_destino, exist_ok=True)

    n_cols = len(matriz.columns)
    largura = 15 if eh_horario else 18
    altura = max(4.8, len(matriz.index) * 0.72 + 1.8)
    fig, ax = plt.subplots(figsize=(largura, altura))

    if modo == "contagem":
        cmap = plt.cm.YlGnBu.copy()
        cmap.set_under("#b71c1c")  # 0 leituras = vermelho escuro contrastante
        valores_positivos = matriz.values[matriz.values > 0]
        vmax = float(np.nanpercentile(valores_positivos, 98)) if len(valores_positivos) > 0 else 1.0

        sns.heatmap(
            matriz,
            ax=ax,
            cmap=cmap,
            vmin=0.5,
            vmax=max(1.0, vmax),
            annot=eh_horario,
            fmt=".0f",
            annot_kws={"size": 8.5, "weight": "bold"} if eh_horario else None,
            cbar_kws={"label": f"{rotulo_barra} (Vermelho = 0)", "extend": "min"},
            linewidths=0.4 if eh_horario else 0.0,
            linecolor="#ffffff",
        )

        patch_zero = mpatches.Patch(
            color="#b71c1c",
            label="0 leituras (Falha horizontal = prédio isolado | Faixa vertical = queda global GreenMonitoring)",
        )
        ax.legend(
            handles=[patch_zero],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22 if not eh_horario else -0.16),
            frameon=False,
            fontsize=9.5,
        )
    else:
        cmap_in = plt.cm.YlOrRd.copy()
        sns.heatmap(
            matriz,
            ax=ax,
            cmap=cmap_in,
            vmin=0,
            vmax=24,
            cbar_kws={
                "label": rotulo_barra,
                "ticks": [0, 4, 8, 12, 16, 20, 24],
            },
            linewidths=0.0,
        )

    if eh_horario:
        ax.set_xticks(np.arange(n_cols) + 0.5)
        ax.set_xticklabels(matriz.columns, rotation=0, ha="center", fontsize=9.5)
        ax.set_xlabel("Hora do Dia (00h às 23h)", fontsize=11, fontweight="bold")
    else:
        passo = max(1, int(np.ceil(n_cols / max_ticks_x)))
        indices = list(range(0, n_cols, passo))
        if (n_cols - 1) - indices[-1] >= max(1, passo // 2):
            indices.append(n_cols - 1)
        ax.set_xticks([i + 0.5 for i in indices])
        ax.set_xticklabels(
            [matriz.columns[i] for i in indices],
            rotation=35,
            ha="right",
            fontsize=9.5,
        )
        ax.set_xlabel("Data (Período Monitorado)", fontsize=11, fontweight="bold")

    ax.set_title(titulo, fontsize=14, fontweight="bold", pad=16)
    ax.set_ylabel("Prédio / Medidor", fontsize=11, fontweight="bold")
    ax.tick_params(axis="y", rotation=0, labelsize=10.5)

    plt.tight_layout()
    caminho_saida = os.path.join(pasta_destino, nome_arquivo)
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()
    print(f"🔥 Heatmap salvo: {caminho_saida}")


# ==============================================================================
# ORQUESTRADOR EM LOTE (BAIXO CONSUMO DE RAM PARA WSL2)
# ==============================================================================
def processar_lote_telemetria(
    caminhos_dict,
    pasta_base="graficos_telemetria",
    usar_apenas_sigla=False,
    unidade_uptime="dias",
    dias_especificos=None,
    max_dias_diarios=5,
    min_duracao_queda_sistema_min=30,
    fuso_local="America/Fortaleza",
    dpi=300,
):
    """
    Executa as 4 análises em lote otimizado para memória:
      - usar_apenas_sigla=False -> usa a coluna 'item_name' do CSV.
      - usar_apenas_sigla=True  -> usa exatamente as chaves de caminhos_dict (CCET, BIO, ...).
    """
    os.makedirs(pasta_base, exist_ok=True)
    colunas_fase1 = {
        "device.timestamp",
        "voltage.phase.a",
        "item_name",
        "device.id",
    }

    print("=" * 65)
    print("FASE 1/2 — MAPEAMENTO MULTI-PRÉDIO E DETECÇÃO DE QUEDAS DO SISTEMA")
    print("=" * 65)

    series_15min = {}
    series_hora = {}
    series_dia = {}
    rotulos_predios = {}

    for chave_predio, caminho_csv in caminhos_dict.items():
        if not os.path.exists(caminho_csv):
            print(f"❌ Arquivo não encontrado: {caminho_csv}")
            continue

        print(f"📥 Coletando disponibilidade elétrica de: {chave_predio}")
        try:
            df_leve = pd.read_csv(
                caminho_csv,
                usecols=lambda c: c in colunas_fase1,
                low_memory=False,
            )
            df_leve = preparar_dados_telemetria(df_leve, fuso_local=fuso_local)
            rotulo = _obter_rotulo_predio(
                df_leve, chave_predio, usar_apenas_sigla=usar_apenas_sigla
            )
            rotulos_predios[chave_predio] = rotulo

            if "voltage.phase.a" in df_leve.columns:
                df_elet = df_leve[df_leve["voltage.phase.a"].notna()].set_index("device.timestamp")
                if not df_elet.empty:
                    series_15min[rotulo] = df_elet["voltage.phase.a"].resample("15min").count()
                    series_hora[rotulo] = df_elet["voltage.phase.a"].resample("h").count()
                    series_dia[rotulo] = df_elet["voltage.phase.a"].resample("D").count()
        except Exception as e:
            print(f"❌ Erro na Fase 1 ({chave_predio}): {e}")
        finally:
            if "df_leve" in locals():
                del df_leve
            gc.collect()

    df_15min = pd.DataFrame(series_15min).fillna(0).sort_index()
    df_hora = pd.DataFrame(series_hora).fillna(0).sort_index()
    df_dia = pd.DataFrame(series_dia).fillna(0).sort_index()

    quedas_sistema = _detectar_quedas_globais(
        df_15min, min_duracao_min=min_duracao_queda_sistema_min
    )
    print(
        f"\n🚨 Quedas globais do sistema GreenMonitoring detectadas "
        f"(>= {min_duracao_queda_sistema_min} min sem leituras no campus): {len(quedas_sistema)}"
    )
    for ini, fim in quedas_sistema[:10]:
        dur_h = (fim - ini).total_seconds() / 3600.0
        print(f"   • {ini.strftime('%d/%m/%Y %H:%M')} até {fim.strftime('%d/%m/%Y %H:%M')} ({dur_h:.2f} h)")

    pasta_hm = os.path.join(pasta_base, "04_heatmap_disponibilidade")

    # Gráfico 4A: Heatmap Macro Diário (Contagem de Leituras Elétricas)
    if not df_dia.empty:
        grade_diaria = pd.date_range(df_dia.index.min(), df_dia.index.max(), freq="D")
        df_dia_full = df_dia.reindex(grade_diaria, fill_value=0)
        matriz_macro = df_dia_full.T
        matriz_macro.columns = [c.strftime("%d/%m/%y") for c in matriz_macro.columns]
        plotar_heatmap_disponibilidade(
            matriz_macro,
            titulo="Heatmap de Disponibilidade Multi-Prédio — Contagem Diária de Leituras Elétricas",
            nome_arquivo="Heatmap_Disponibilidade_Macro_Diario.png",
            rotulo_barra="Leituras elétricas / dia",
            modo="contagem",
            eh_horario=False,
            pasta_destino=pasta_hm,
            dpi=dpi,
        )

    # Gráfico 4B: Heatmap Macro Diário (Horas Reais sem Leitura por Dia: 0 a 24 h)
    if not df_hora.empty:
        ini_h = df_hora.index.min().floor("D")
        fim_h = df_hora.index.max().floor("D") + pd.Timedelta(hours=23)
        grade_horaria = pd.date_range(ini_h, fim_h, freq="h")
        df_hora_full = df_hora.reindex(grade_horaria, fill_value=0)

        df_horas_sem_leitura = (df_hora_full == 0).resample("D").sum()
        matriz_in = df_horas_sem_leitura.T
        matriz_in.columns = [c.strftime("%d/%m/%y") for c in matriz_in.columns]
        plotar_heatmap_disponibilidade(
            matriz_in,
            titulo="Heatmap Multi-Prédio — Horas Sem Leitura Elétrica por Dia (0 a 24 h)",
            nome_arquivo="Heatmap_Horas_Inativo_Macro_Diario.png",
            rotulo_barra="Horas sem leitura / dia (0–24 h)",
            modo="inatividade_diaria",
            eh_horario=False,
            pasta_destino=pasta_hm,
            dpi=dpi,
        )

        dias_heatmap_horario = []
        if dias_especificos:
            dias_heatmap_horario = [
                pd.to_datetime(d, dayfirst=True).strftime("%Y-%m-%d")
                for d in dias_especificos
            ]
        else:
            horas_zero_campus_por_dia = (df_hora_full.sum(axis=1) == 0).resample("D").sum()
            dias_transicao = horas_zero_campus_por_dia[
                (horas_zero_campus_por_dia >= 1) & (horas_zero_campus_por_dia < 24)
            ].sort_values(ascending=False)

            dias_heatmap_horario = [
                d.strftime("%Y-%m-%d") for d in dias_transicao.head(max_dias_diarios).index
            ]
            if len(dias_heatmap_horario) < max_dias_diarios:
                dias_falha_parcial = (
                    (df_hora_full == 0).sum(axis=1).resample("D").sum()
                )
                dias_falha_parcial = dias_falha_parcial[dias_falha_parcial > 0].sort_values(
                    ascending=False
                )
                for d in dias_falha_parcial.index:
                    iso = d.strftime("%Y-%m-%d")
                    if iso not in dias_heatmap_horario:
                        dias_heatmap_horario.append(iso)
                    if len(dias_heatmap_horario) >= max_dias_diarios:
                        break

        # Gráfico 4C: Heatmaps Horários (00h–23h com valores anotados por hora)
        for dia_iso in dias_heatmap_horario:
            idx_24h = pd.date_range(f"{dia_iso} 00:00:00", f"{dia_iso} 23:00:00", freq="h")
            sub_hora = df_hora_full.reindex(idx_24h, fill_value=0).T
            sub_hora.columns = [c.strftime("%Hh") for c in sub_hora.columns]
            dia_br = pd.to_datetime(dia_iso).strftime("%d/%m/%Y")
            plotar_heatmap_disponibilidade(
                sub_hora,
                titulo=f"Heatmap Horário de Disponibilidade Multi-Prédio — {dia_br} (00h–23h)",
                nome_arquivo=f"Heatmap_Horario_{dia_iso.replace('-', '_')}.png",
                rotulo_barra="Leituras elétricas / hora",
                modo="contagem",
                eh_horario=True,
                pasta_destino=pasta_hm,
                dpi=dpi,
            )
    else:
        dias_heatmap_horario = []

    del df_15min, df_hora, df_dia, series_15min, series_hora, series_dia
    gc.collect()

    # ==========================================================================
    # FASE 2: PROCESSAMENTO INDIVIDUAL EM LOTE (GRÁFICOS 1, 2 E 3)
    # ==========================================================================
    print("\n" + "=" * 65)
    print("FASE 2/2 — GRÁFICOS INDIVIDUAIS EM LOTE (UPTIME, EVENTOS, RSSI)")
    print("=" * 65)

    colunas_fase2 = set(COLUNAS_TELEMETRIA)

    # Pastas dedicadas para o Gráfico 2 (Macro e Diário separados por grandeza)
    pasta_vc_macro = os.path.join(
        pasta_base, "02_eletrico_lastgasp_inatividade/tensao_corrente_macro"
    )
    pasta_pot_macro = os.path.join(
        pasta_base, "02_eletrico_lastgasp_inatividade/potencia_ativa_macro"
    )
    pasta_vc_diario = os.path.join(
        pasta_base, "02_eletrico_lastgasp_inatividade/tensao_corrente_diario"
    )
    pasta_pot_diario = os.path.join(
        pasta_base, "02_eletrico_lastgasp_inatividade/potencia_ativa_diario"
    )

    for chave_predio, caminho_csv in caminhos_dict.items():
        if not os.path.exists(caminho_csv):
            continue

        print(f"\n🚀 Processando telemetria completa: {chave_predio}")
        try:
            df = pd.read_csv(
                caminho_csv,
                usecols=lambda c: c in colunas_fase2,
                low_memory=False,
            )
            df = preparar_dados_telemetria(df, fuso_local=fuso_local)
            df = calcular_potencia_ativa_total(df)

            nome_predio = rotulos_predios.get(
                chave_predio,
                _obter_rotulo_predio(
                    df, chave_predio, usar_apenas_sigla=usar_apenas_sigla
                ),
            )

            # Gráfico 1: Dente de Serra (device.uptime)
            plotar_uptime_dente_de_serra(
                df=df,
                nome_predio=nome_predio,
                quedas_sistema=quedas_sistema,
                unidade=unidade_uptime,
                pasta_destino=os.path.join(pasta_base, "01_uptime_dente_de_serra"),
                dpi=dpi,
            )

            # Gráfico 2 (Macro): Tensão+Corrente (3+3 fases) e Potência Ativa Total em pastas separadas
            plotar_serie_eletrica_eventos(
                df=df,
                nome_predio=nome_predio,
                modo="tensao_corrente",
                quedas_sistema=quedas_sistema,
                data_dia=None,
                pasta_destino=pasta_vc_macro,
                dpi=dpi,
            )
            plotar_serie_eletrica_eventos(
                df=df,
                nome_predio=nome_predio,
                modo="potencia",
                quedas_sistema=quedas_sistema,
                data_dia=None,
                pasta_destino=pasta_pot_macro,
                dpi=dpi,
            )

            # Gráfico 3 (Macro): Gaps vs RSSI
            plotar_gaps_vs_rssi(
                df=df,
                nome_predio=nome_predio,
                quedas_sistema=quedas_sistema,
                data_dia=None,
                pasta_destino=os.path.join(pasta_base, "03_gaps_vs_rssi/macro"),
                dpi=dpi,
            )

            # Seleção de dias para gerar visões de DIA INTEIRO (00h–23h59)
            dias_para_zoom = set()
            if dias_especificos:
                for d in dias_especificos:
                    dias_para_zoom.add(pd.to_datetime(d, dayfirst=True).strftime("%Y-%m-%d"))
            else:
                if "lastgasp" in df.columns:
                    datas_lg = (
                        df.loc[df["lastgasp"].notna(), "device.timestamp"]
                        .dt.strftime("%Y-%m-%d")
                        .unique()
                    )
                    for d in datas_lg[:max_dias_diarios]:
                        dias_para_zoom.add(d)

                for d in dias_heatmap_horario:
                    if len(dias_para_zoom) < max_dias_diarios:
                        dias_para_zoom.add(d)

            # Gráfico 2 (Diário): pastas separadas para tensao_corrente_diario e potencia_ativa_diario
            for dia_iso in sorted(dias_para_zoom):
                plotar_serie_eletrica_eventos(
                    df=df,
                    nome_predio=nome_predio,
                    modo="tensao_corrente",
                    quedas_sistema=quedas_sistema,
                    data_dia=dia_iso,
                    pasta_destino=pasta_vc_diario,
                    dpi=dpi,
                )
                plotar_serie_eletrica_eventos(
                    df=df,
                    nome_predio=nome_predio,
                    modo="potencia",
                    quedas_sistema=quedas_sistema,
                    data_dia=dia_iso,
                    pasta_destino=pasta_pot_diario,
                    dpi=dpi,
                )
                plotar_gaps_vs_rssi(
                    df=df,
                    nome_predio=nome_predio,
                    quedas_sistema=quedas_sistema,
                    data_dia=dia_iso,
                    pasta_destino=os.path.join(
                        pasta_base, "03_gaps_vs_rssi/diarios_dia_inteiro"
                    ),
                    dpi=dpi,
                )

        except Exception as e:
            print(f"❌ Erro ao processar {chave_predio}: {e}")
        finally:
            if "df" in locals():
                del df
            gc.collect()
            print(f"🧹 Memória de {chave_predio} liberada.")

    print(f"\n🎉 PIPELINE DE TELEMETRIA FINALIZADO! Gráficos salvos em '{pasta_base}/'.")