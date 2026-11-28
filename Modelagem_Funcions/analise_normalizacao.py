import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler


def _coletar_series_normalizadas_em_lote(caminhos_5min, coluna, frac_treino=0.75):
    """
    Carrega 1 prédio por vez, remove NaN e congelamentos, ajusta MinMax, Standard e Robust
    EXCLUSIVAMENTE nos primeiros `frac_treino` (75%) cronológicos e retorna vetores float32
    + tabela estatística comparativa (incluindo a razão de compressão da faixa normal).
    """
    predios_ordem = []
    dados = {
        "Bruto": [],
        "MinMaxScaler": [],
        "StandardScaler": [],
        "RobustScaler": [],
    }
    estatisticas = []

    for predio, caminho in caminhos_5min.items():
        if not os.path.exists(caminho):
            continue

        df = pd.read_csv(
            caminho,
            usecols=lambda c: c in {coluna, "flag_congelamento"},
            low_memory=False,
        )
        if coluna not in df.columns:
            del df
            gc.collect()
            continue

        if "flag_congelamento" in df.columns:
            df = df[df["flag_congelamento"] == 0]

        serie = pd.to_numeric(df[coluna], errors="coerce").dropna().values.astype("float32")
        del df
        gc.collect()

        if len(serie) < 50:
            continue

        corte = max(10, int(len(serie) * frac_treino))
        treino = serie[:corte].reshape(-1, 1)
        completo = serie.reshape(-1, 1)

        mm = MinMaxScaler().fit(treino)
        st = StandardScaler().fit(treino)
        rb = RobustScaler().fit(treino)

        s_mm = mm.transform(completo).ravel().astype("float32")
        s_st = st.transform(completo).ravel().astype("float32")
        s_rb = rb.transform(completo).ravel().astype("float32")

        predios_ordem.append(predio)
        dados["Bruto"].append(serie)
        dados["MinMaxScaler"].append(s_mm)
        dados["StandardScaler"].append(s_st)
        dados["RobustScaler"].append(s_rb)

        # Métricas quantitativas para a tabela do Capítulo 6
        q05_b, q50_b, q95_b = np.percentile(serie, [5, 50, 95])
        q05_mm, q95_mm = np.percentile(s_mm, [5, 95])
        amp_mm = float(np.max(s_mm) - np.min(s_mm))
        frac_faixa_mm = 100.0 * (q95_mm - q05_mm) / amp_mm if amp_mm > 0 else 0.0

        q05_rb, q50_rb, q95_rb = np.percentile(s_rb, [5, 50, 95])

        estatisticas.append({
            "Variavel": coluna,
            "Predio": predio,
            "N_Validos": len(serie),
            "Bruto_Min": round(float(np.min(serie)), 2),
            "Bruto_Q05": round(float(q05_b), 2),
            "Bruto_Mediana": round(float(q50_b), 2),
            "Bruto_Q95": round(float(q95_b), 2),
            "Bruto_Max": round(float(np.max(serie)), 2),
            "MinMax_Q05": round(float(q05_mm), 4),
            "MinMax_Q95": round(float(q95_mm), 4),
            "MinMax_Faixa_Normal_%": round(frac_faixa_mm, 2),
            "Robust_Q05": round(float(q05_rb), 3),
            "Robust_Mediana": round(float(q50_rb), 3),
            "Robust_Q95": round(float(q95_rb), 3),
            "Robust_Min": round(float(np.min(s_rb)), 2),
            "Robust_Max": round(float(np.max(s_rb)), 2),
        })

    return predios_ordem, dados, pd.DataFrame(estatisticas)


def _plotar_painel_2x2(
    predios,
    dados,
    titulo_geral,
    unidade_bruta,
    caminho_saida,
    dpi=300,
):
    """Gera painel comparativo 2x2: Bruto vs MinMaxScaler vs StandardScaler vs RobustScaler."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    config = [
        ("Bruto", f"1. Dados Brutos ({unidade_bruta})", unidade_bruta, "#546e7a"),
        ("MinMaxScaler", "2. MinMaxScaler (ajustado no treino 75%)", "Escala [0, 1]", "#d84315"),
        ("StandardScaler", "3. StandardScaler (Z-score, treino 75%)", "Desvios-padrão (z)", "#1565c0"),
        ("RobustScaler", "4. RobustScaler (Mediana / IQR, treino 75%)", "Unidades de IQR", "#2e7d32"),
    ]

    for ax, (chave, subtitulo, ylabel, cor) in zip(axes.flat, config):
        bp = ax.boxplot(
            dados[chave],
            labels=predios,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker=".", markersize=2.2, alpha=0.25, markeredgecolor=cor),
            medianprops=dict(color="black", linewidth=1.6),
            boxprops=dict(facecolor=cor, alpha=0.35, edgecolor=cor, linewidth=1.2),
            whiskerprops=dict(color=cor, linewidth=1.1),
            capprops=dict(color=cor, linewidth=1.1),
        )
        if chave in ("StandardScaler", "RobustScaler"):
            ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.set_title(subtitulo, fontsize=12, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", labelsize=10)

    fig.suptitle(titulo_geral, fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()
    print(f"  ✅ Painel salvo: {caminho_saida}")


def _plotar_zoom_faixa_normal(
    predios,
    dados,
    titulo_geral,
    caminho_saida,
    lim_zoom_robust=(-4.5, 4.5),
    dpi=300,
):
    """
    Painel 1x3 focado na faixa operacional normal (sem ocultar os boxes pelos outliers extremos),
    evidenciando a compressão do MinMaxScaler versus o alinhamento do RobustScaler em torno de 0.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    config = [
        ("MinMaxScaler", "MinMaxScaler — Faixa Completa [0, 1]", (0.0, 1.05), "#d84315"),
        ("StandardScaler", "StandardScaler — Zoom [-4.5, 4.5]", lim_zoom_robust, "#1565c0"),
        ("RobustScaler", "RobustScaler — Zoom [-4.5, 4.5]", lim_zoom_robust, "#2e7d32"),
    ]

    for ax, (chave, subtitulo, ylims, cor) in zip(axes, config):
        ax.boxplot(
            dados[chave],
            labels=predios,
            patch_artist=True,
            showfliers=False,  # Oculta pontos extremos apenas no zoom para expor alinhamento dos Q25-Q75
            medianprops=dict(color="black", linewidth=1.8),
            boxprops=dict(facecolor=cor, alpha=0.4, edgecolor=cor, linewidth=1.3),
            whiskerprops=dict(color=cor, linewidth=1.2),
            capprops=dict(color=cor, linewidth=1.2),
        )
        if chave != "MinMaxScaler":
            ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.set_ylim(ylims)
        ax.set_title(subtitulo, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", rotation=20, labelsize=9.5)

    fig.suptitle(titulo_geral, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    del fig
    gc.collect()
    print(f"  ✅ Zoom salvo: {caminho_saida}")


def executar_analise_normalizacao(
    caminhos_5min,
    pasta_graficos="graficos_modelagem/01_normalizacao",
    pasta_auxiliar="tabelas_auxiliares",
    frac_treino=0.75,
    dpi=300,
):
    """
    Executa em lote o comparativo de normalização para Tensão (voltage.phase.a)
    e Potência Ativa Total (active_power.total), gerando 4 gráficos 300 DPI + CSV resumo.
    """
    os.makedirs(pasta_graficos, exist_ok=True)
    os.makedirs(pasta_auxiliar, exist_ok=True)

    print("\n" + "=" * 70)
    print("ETAPA 5 — ANÁLISE COMPARATIVA DE NORMALIZAÇÃO (TREINO 75% POR PRÉDIO)")
    print("=" * 70)

    tabelas = []

    # 1. Tensão Fase A
    print("📊 Avaliando normalizadores em 'voltage.phase.a'...")
    pred_v, dados_v, tab_v = _coletar_series_normalizadas_em_lote(
        caminhos_5min, coluna="voltage.phase.a", frac_treino=frac_treino
    )
    if pred_v:
        _plotar_painel_2x2(
            pred_v,
            dados_v,
            titulo_geral="Comparação de Normalizadores — Tensão Fase A (7 Prédios UFMA)",
            unidade_bruta="Tensão (V)",
            caminho_saida=os.path.join(pasta_graficos, "01_normalizacao_tensao_painel.png"),
            dpi=dpi,
        )
        _plotar_zoom_faixa_normal(
            pred_v,
            dados_v,
            titulo_geral="Zoom da Faixa Operacional Normal — Tensão Fase A (Compressão MinMax vs. RobustScaler)",
            caminho_saida=os.path.join(pasta_graficos, "02_normalizacao_tensao_zoom.png"),
            dpi=dpi,
        )
        tabelas.append(tab_v)
    del dados_v
    gc.collect()

    # 2. Potência Ativa Total
    print("📊 Avaliando normalizadores em 'active_power.total'...")
    pred_p, dados_p, tab_p = _coletar_series_normalizadas_em_lote(
        caminhos_5min, coluna="active_power.total", frac_treino=frac_treino
    )
    if pred_p:
        _plotar_painel_2x2(
            pred_p,
            dados_p,
            titulo_geral="Comparação de Normalizadores — Potência Ativa Total (7 Prédios UFMA)",
            unidade_bruta="Potência Ativa (kW)",
            caminho_saida=os.path.join(pasta_graficos, "03_normalizacao_potencia_painel.png"),
            dpi=dpi,
        )
        _plotar_zoom_faixa_normal(
            pred_p,
            dados_p,
            titulo_geral="Zoom da Faixa Operacional Normal — Potência Ativa Total (Alinhamento entre Prédios)",
            caminho_saida=os.path.join(pasta_graficos, "04_normalizacao_potencia_zoom.png"),
            dpi=dpi,
        )
        tabelas.append(tab_p)
    del dados_p
    gc.collect()

    df_estat = pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()
    caminho_csv = os.path.join(pasta_auxiliar, "resumo_normalizacao_estatisticas.csv")
    df_estat.to_csv(caminho_csv, index=False)
    print(f"📄 Estatísticas salvas em: {caminho_csv}")

    return df_estat