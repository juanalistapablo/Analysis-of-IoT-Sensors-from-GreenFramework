import os
import gc
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

COLUNAS_GRUPO_A = [
    "active_power.total",
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
]

NOMES_CANAIS_CURTOS = {
    "active_power.total": "Potência Ativa",
    "voltage.phase.a": "Tensão A",
    "voltage.phase.b": "Tensão B",
    "voltage.phase.c": "Tensão C",
    "current.phase.a": "Corrente A",
    "current.phase.b": "Corrente B",
    "current.phase.c": "Corrente C",
}

CORES_CANAIS = {
    "active_power.total": "#1565c0",
    "voltage.phase.a": "#c62828",
    "voltage.phase.b": "#ef6c00",
    "voltage.phase.c": "#f9a825",
    "current.phase.a": "#2e7d32",
    "current.phase.b": "#00838f",
    "current.phase.c": "#6a1b9a",
}


def _carregar_limiares_predios(predios, T=12, versao="v1", pasta_modelos="modelos_treinados"):
    limiares = {}
    for p in predios:
        arq = os.path.join(pasta_modelos, p, f"lstm_ae_T{T}_{versao}", "limiares.json")
        if os.path.exists(arq):
            with open(arq, "r", encoding="utf-8") as f:
                limiares[p] = json.load(f)
    return limiares


def _calcular_delta_v_espacial(
    predios,
    T=12,
    versao="v1",
    pasta_series_5min="tabelas_auxiliares/series_5min",
    pasta_modelos="modelos_treinados",
):
    """
    Calcula o desvio espacial de tensão ΔV_i(t) na Camada 3:
      1) Carrega a tensão média trifásica de cada prédio e aplica o RobustScaler salvo no treino.
      2) Para cada instante t e cada prédio i, calcula a diferença entre a tensão normalizada
         de i e a mediana das tensões normalizadas dos DEMAIS prédios online no instante t.
    """
    series_v_norm = {}
    for p in predios:
        arq_5m = os.path.join(pasta_series_5min, f"{p}_5min.csv")
        arq_sc = os.path.join(pasta_modelos, p, f"lstm_ae_T{T}_{versao}", "scaler_eletrico.joblib")
        if not (os.path.exists(arq_5m) and os.path.exists(arq_sc)):
            continue

        df_s = pd.read_csv(arq_5m, usecols=["timestamp"] + COLUNAS_GRUPO_A, low_memory=False)
        df_s["timestamp"] = pd.to_datetime(df_s["timestamp"])
        valido = df_s[COLUNAS_GRUPO_A].notna().all(axis=1)
        df_s = df_s.loc[valido].copy()

        scaler = joblib.load(arq_sc)
        X_norm = scaler.transform(df_s[COLUNAS_GRUPO_A].values.astype(np.float32))
        # Média das 3 tensões normalizadas (índices 1, 2, 3 de COLUNAS_GRUPO_A)
        v_med_norm = X_norm[:, 1:4].mean(axis=1).astype(np.float32)

        series_v_norm[p] = pd.Series(v_med_norm, index=df_s["timestamp"], name=p)
        del df_s, X_norm
        gc.collect()

    if not series_v_norm:
        return pd.DataFrame(), pd.DataFrame()

    df_v_campus = pd.DataFrame(series_v_norm).sort_index()
    df_delta_v = pd.DataFrame(index=df_v_campus.index, columns=df_v_campus.columns, dtype="float32")

    for p in df_v_campus.columns:
        outros = [c for c in df_v_campus.columns if c != p]
        mediana_outros = df_v_campus[outros].median(axis=1, skipna=True)
        df_delta_v[p] = (df_v_campus[p] - mediana_outros).astype("float32")

    return df_v_campus, df_delta_v


def auditar_eventos_eda_detalhado(
    predios=("CCET", "PF", "CCH", "CCSO", "ODONTO", "IEE", "BIO"),
    T=12,
    versao="v1",
    pasta_resultados="resultados_anomalias",
    pasta_modelos="modelos_treinados",
    caminho_eventos_eda="tabelas_auxiliares/eventos_eda_referencia.csv",
):
    """
    Audita evento por evento do catálogo da EDA: pico de MSE, SNR, detecção em P95/P99/P95_regime,
    detecção no Isolation Forest, canal dominante e % de contribuição (MSE_j).
    """
    if not os.path.exists(caminho_eventos_eda):
        print(f"⚠️ Catálogo não encontrado: {caminho_eventos_eda}")
        return pd.DataFrame()

    df_ev = pd.read_csv(caminho_eventos_eda)
    limiares = _carregar_limiares_predios(predios, T=T, versao=versao, pasta_modelos=pasta_modelos)
    cols_mse = [f"mse_{c}" for c in COLUNAS_GRUPO_A]

    linhas = []
    for p in predios:
        arq_anom = os.path.join(pasta_resultados, f"{p}_anomalias_T{T}.csv")
        if not os.path.exists(arq_anom):
            continue

        ev_p = df_ev[(df_ev["predio"] == p) & (df_ev["camada"] == "Camada_2")]
        if ev_p.empty:
            continue

        df_a = pd.read_csv(arq_anom, low_memory=False)
        df_a["data"] = df_a["timestamp"].str.slice(0, 10)
        p95 = float(limiares[p]["P95"])
        p99 = float(limiares[p]["P99"])

        for _, ev in ev_p.iterrows():
            sub = df_a[df_a["data"] == ev["data"]]
            if sub.empty:
                linhas.append({
                    "Predio": p,
                    "Data": ev["data"],
                    "Categoria_EDA": ev["categoria"],
                    "Split": "Sem Janela",
                    "Janelas_Dia": 0,
                    "Pico_MSE": np.nan,
                    "SNR_P95": np.nan,
                    "Pego_P95": False,
                    "Pego_P95_Regime": False,
                    "Pego_P99": False,
                    "Pego_IForest_P95": False,
                    "Hora_Pico": None,
                    "Canal_Dominante_Pico": None,
                    "Pct_Dominante_Pico": np.nan,
                })
                continue

            idx_max = sub["mse_lstm"].idxmax()
            row_pico = sub.loc[idx_max]
            pico_mse = float(row_pico["mse_lstm"])

            # Contribuição média dos canais nas janelas acima de P95 (ou no pico se não cruzar P95)
            sub_alerta = sub[sub["alerta_lstm_p95"] == 1]
            base_contrib = sub_alerta if not sub_alerta.empty else sub.loc[[idx_max]]
            medias_c = base_contrib[cols_mse].mean()
            soma_c = max(float(medias_c.sum()), 1e-12)

            reg = {
                "Predio": p,
                "Data": ev["data"],
                "Categoria_EDA": ev["categoria"],
                "Split": str(row_pico["split"]),
                "Janelas_Dia": int(len(sub)),
                "Pico_MSE": round(pico_mse, 5),
                "SNR_P95": round(pico_mse / max(p95, 1e-12), 2),
                "Pego_P95": bool(pico_mse > p95),
                "Pego_P95_Regime": bool((sub["alerta_lstm_p95_regime"] == 1).any()),
                "Pego_P99": bool(pico_mse > p99),
                "Pego_IForest_P95": bool((sub["alerta_iforest_p95"] == 1).any()),
                "Hora_Pico": str(row_pico["timestamp"])[11:16],
                "Canal_Dominante_Pico": NOMES_CANAIS_CURTOS.get(row_pico["canal_dominante"], row_pico["canal_dominante"]),
                "Pct_Dominante_Pico": float(row_pico["pct_canal_dominante"]),
            }
            for c in COLUNAS_GRUPO_A:
                reg[f"pct_{c}"] = round(100.0 * float(medias_c[f"mse_{c}"]) / soma_c, 1)

            linhas.append(reg)

        del df_a
        gc.collect()

    df_out = pd.DataFrame(linhas)
    caminho_out = os.path.join(pasta_resultados, f"auditoria_detalhada_eventos_eda_T{T}.csv")
    df_out.to_csv(caminho_out, index=False)
    print(f"📄 Auditoria detalhada dos eventos da EDA salva em: {caminho_out}")
    return df_out


def executar_camada3_campus(
    predios=("CCET", "PF", "CCH", "CCSO", "ODONTO", "IEE", "BIO"),
    T=12,
    versao="v1",
    pasta_resultados="resultados_anomalias",
    pasta_modelos="modelos_treinados",
    pasta_series_5min="tabelas_auxiliares/series_5min",
    caminho_infra="tabelas_auxiliares/eventos_infraestrutura.csv",
    janela_infra_min=30,
):
    """
    Executa a Camada 3 (cruzamento sincronizado dos 7 prédios em 5 min):
      - Calcula ΔV_i(t) espacial entre os prédios online.
      - Classifica cada janela em alerta P95 (por prédio) em 5 classes físicas interpretáveis.
      - Cruza alertas elétricos com eventos da Camada 1 (lastgasp / reboot_uptime em ±30 min).
    """
    print("\n" + "=" * 72)
    print("ETAPA 8.3 — CAMADA 3: CRUZAMENTO SINCRONIZADO DO CAMPUS E ΔV_i(t)")
    print("=" * 72)

    _, df_delta_v = _calcular_delta_v_espacial(
        predios=predios,
        T=T,
        versao=versao,
        pasta_series_5min=pasta_series_5min,
        pasta_modelos=pasta_modelos,
    )

    alertas_list = []
    for p in predios:
        arq = os.path.join(pasta_resultados, f"{p}_anomalias_T{T}.csv")
        if not os.path.exists(arq):
            continue

        df_a = pd.read_csv(arq, low_memory=False)
        # Mantém apenas janelas em alerta P95 (global ou por regime) para economia de RAM
        sub = df_a[(df_a["alerta_lstm_p95"] == 1) | (df_a["alerta_lstm_p95_regime"] == 1)].copy()
        if sub.empty:
            del df_a
            gc.collect()
            continue

        sub["timestamp"] = pd.to_datetime(sub["timestamp"])
        if p in df_delta_v.columns:
            sub["delta_v_espacial"] = df_delta_v[p].reindex(sub["timestamp"]).values
        else:
            sub["delta_v_espacial"] = np.nan

        alertas_list.append(sub)
        del df_a
        gc.collect()

    if not alertas_list:
        print("⚠️ Nenhuma janela em alerta encontrada.")
        return pd.DataFrame(), pd.DataFrame()

    df_alertas = pd.concat(alertas_list, ignore_index=True)
    del alertas_list, df_delta_v
    gc.collect()

    # Grupos de canal dominante (Tensão vs Carga/Corrente)
    canais_v = {"voltage.phase.a", "voltage.phase.b", "voltage.phase.c"}
    canais_i = {"current.phase.a", "current.phase.b", "current.phase.c"}
    df_alertas["grupo_canal"] = np.where(
        df_alertas["canal_dominante"].isin(canais_v),
        "Tensao",
        np.where(df_alertas["canal_dominante"].isin(canais_i), "Corrente", "Potencia"),
    )

    # Conta quantos prédios distintos dispararam alerta P95 no MESMO instante de 5 min
    ativos_p95 = df_alertas[df_alertas["alerta_lstm_p95"] == 1]
    simult_total = ativos_p95.groupby("timestamp")["predio"].nunique().rename("n_predios_simultaneos")
    simult_tensao = (
        ativos_p95[ativos_p95["grupo_canal"] == "Tensao"]
        .groupby("timestamp")["predio"]
        .nunique()
        .rename("n_predios_tensao_simult")
    )
    simult_carga = (
        ativos_p95[ativos_p95["grupo_canal"].isin(["Potencia", "Corrente"])]
        .groupby("timestamp")["predio"]
        .nunique()
        .rename("n_predios_carga_simult")
    )

    df_alertas = df_alertas.merge(simult_total, on="timestamp", how="left")
    df_alertas = df_alertas.merge(simult_tensao, on="timestamp", how="left")
    df_alertas = df_alertas.merge(simult_carga, on="timestamp", how="left")
    for c in ["n_predios_simultaneos", "n_predios_tensao_simult", "n_predios_carga_simult"]:
        df_alertas[c] = df_alertas[c].fillna(0).astype("int8")

    # Classificação física da Camada 3
    hora = df_alertas["timestamp"].dt.hour
    nao_letivo = df_alertas["perfil_dia"].isin(["S", "P", "F"])
    madrugada = (hora >= 0) & (hora < 6)

    condicoes = [
        (df_alertas["n_predios_tensao_simult"] >= 2),
        (df_alertas["n_predios_carga_simult"] >= 2) & nao_letivo,
        (df_alertas["grupo_canal"] == "Tensao") & (df_alertas["n_predios_tensao_simult"] <= 1),
        (df_alertas["grupo_canal"].isin(["Potencia", "Corrente"])) & (madrugada | df_alertas["perfil_dia"].isin(["P", "S"])),
    ]
    classes = [
        "Disturbio_Sistemico_Campus",
        "Evento_Extraordinario_Campus",
        "Afundamento_ou_Falha_Local_Tensao",
        "Desperdicio_Noturno_ou_Feriado",
    ]
    df_alertas["classe_camada3"] = np.select(
        condicoes, classes, default="Anomalia_Carga_ou_Fase_Local"
    )

    # Cruzamento com Camada 1 (lastgasp / reboot_uptime em janela de ±30 min no mesmo prédio)
    df_alertas["proximo_evento_infra"] = "Nenhum"
    if os.path.exists(caminho_infra):
        df_inf = pd.read_csv(caminho_infra, low_memory=False)
        if not df_inf.empty and "tipo_evento" in df_inf.columns:
            df_inf = df_inf[df_inf["tipo_evento"].isin(["lastgasp", "reboot_uptime"])].copy()
            df_inf["timestamp"] = pd.to_datetime(df_inf["timestamp"])
            tol = pd.Timedelta(minutes=janela_infra_min)

            for p in df_alertas["predio"].unique():
                inf_p = df_inf[df_inf["predio"] == p].sort_values("timestamp")
                if inf_p.empty:
                    continue
                idx_p = df_alertas["predio"] == p
                ts_al = df_alertas.loc[idx_p, ["timestamp"]].sort_values("timestamp")
                merged = pd.merge_asof(
                    ts_al,
                    inf_p[["timestamp", "tipo_evento"]],
                    on="timestamp",
                    direction="nearest",
                    tolerance=tol,
                )
                df_alertas.loc[ts_al.index, "proximo_evento_infra"] = merged["tipo_evento"].fillna("Nenhum").values

    # Salva tabela consolidada e resumo por prédio x classe
    arq_cons = os.path.join(pasta_resultados, f"consolidado_campus_camada3_T{T}.csv")
    df_alertas.to_csv(arq_cons, index=False)

    df_resumo_c3 = (
        df_alertas[df_alertas["alerta_lstm_p95"] == 1]
        .pivot_table(index="predio", columns="classe_camada3", values="timestamp", aggfunc="count", fill_value=0)
    )
    df_resumo_c3["TOTAL_ALERTAS_P95"] = df_resumo_c3.sum(axis=1)
    df_resumo_c3["COM_INFRA_30MIN"] = (
        df_alertas[(df_alertas["alerta_lstm_p95"] == 1) & (df_alertas["proximo_evento_infra"] != "Nenhum")]
        .groupby("predio")["timestamp"]
        .count()
        .reindex(df_resumo_c3.index)
        .fillna(0)
        .astype(int)
    )
    arq_res = os.path.join(pasta_resultados, f"resumo_classificacao_camada3_T{T}.csv")
    df_resumo_c3.to_csv(arq_res)

    print(f"✅ Consolidado Camada 3 salvo em: {arq_cons} ({len(df_alertas)} registros em alerta)")
    print(f"✅ Resumo por prédio e classe salvo em: {arq_res}")
    return df_alertas, df_resumo_c3


def gerar_graficos_finais_capitulo7(
    df_auditoria_eda,
    predios=("CCET", "PF", "CCH", "CCSO", "ODONTO", "IEE", "BIO"),
    T=12,
    versao="v1",
    pasta_series_5min="tabelas_auxiliares/series_5min",
    pasta_resultados="resultados_anomalias",
    pasta_modelos="modelos_treinados",
    pasta_graficos="graficos_modelagem/05_camada3_resultados",
    dpi=300,
):
    """
    Gera os Gráficos 5, 6 e 7 obrigatórios do roteiro para o Capítulo 7 (300 DPI):
      - Gráfico 5: Linhas do tempo (Série elétrica real + MSE do LSTM-AE com P95/P99) nos eventos da EDA.
      - Gráfico 6: Mapa de atribuição por canal (MSE_j) em barras empilhadas nos eventos da EDA.
      - Gráfico 7: Painéis sincronizados dos 7 prédios (17/04/2026 sistêmico, 09/11/2025 dominical, 30/03/2026 local).
    """
    os.makedirs(pasta_graficos, exist_ok=True)
    limiares = _carregar_limiares_predios(predios, T=T, versao=versao, pasta_modelos=pasta_modelos)

    print("\n" + "=" * 72)
    print("ETAPA 9 — GERANDO GRÁFICOS FINAIS DO CAPÍTULO 7 (300 DPI)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # GRÁFICO 5: Linha do Tempo Real + MSE nos Eventos Emblemáticos
    # ------------------------------------------------------------------
    casos_timeline = [
        ("PF", "2025-11-28", "voltage.phase.a", "Tensão Fase A (V)", "Afundamento Severo Trifásico — PF (28/11/2025)"),
        ("PF", "2026-10-16", "active_power.total", "Potência Ativa (kW)", "Desperdício Noturno — PF (16/10/2026)"),
        ("CCET", "2026-03-30", "voltage.phase.a", "Tensão Fase A (V)", "Afundamento Local de Tensão — CCET (30/03/2026)"),
        ("IEE", "2025-08-28", "voltage.phase.a", "Tensão Fase A (V)", "Zeramento de Tensão e Pico — IEE (28/08/2025)"),
        ("IEE", "2026-10-19", "active_power.total", "Potência Ativa (kW)", "Zeramento e Queda Retangular — IEE (19/10/2026)"),
        ("ODONTO", "2025-11-24", "voltage.phase.a", "Tensão Fase A (V)", "Afundamento Clínico de Tensão — ODONTO (24/11/2025)"),
        ("BIO", "2026-10-08", "active_power.total", "Potência Ativa (kW)", "Degraus Anômalos de Telemetria — BIO (08/10/2026)"),
    ]

    for predio, data_str, col_real, ylabel_real, titulo in casos_timeline:
        arq_5m = os.path.join(pasta_series_5min, f"{predio}_5min.csv")
        arq_an = os.path.join(pasta_resultados, f"{predio}_anomalias_T{T}.csv")
        if not (os.path.exists(arq_5m) and os.path.exists(arq_an)):
            continue

        d_ini = pd.Timestamp(data_str) - pd.Timedelta(hours=12)
        d_fim = pd.Timestamp(data_str) + pd.Timedelta(days=1, hours=12)

        df_s = pd.read_csv(arq_5m, usecols=["timestamp", col_real], low_memory=False)
        df_s["timestamp"] = pd.to_datetime(df_s["timestamp"])
        df_s = df_s[(df_s["timestamp"] >= d_ini) & (df_s["timestamp"] <= d_fim)]

        df_a = pd.read_csv(arq_an, usecols=["timestamp", "mse_lstm", "alerta_lstm_p95", "alerta_lstm_p99"], low_memory=False)
        df_a["timestamp"] = pd.to_datetime(df_a["timestamp"])
        df_a = df_a[(df_a["timestamp"] >= d_ini) & (df_a["timestamp"] <= d_fim)]

        if df_s.empty or df_a.empty:
            continue

        p95 = float(limiares[predio]["P95"])
        p99 = float(limiares[predio]["P99"])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)

        ax1.plot(df_s["timestamp"], df_s[col_real], color="#1565c0", linewidth=1.6, label=ylabel_real)
        ax1.axvspan(pd.Timestamp(data_str), pd.Timestamp(data_str) + pd.Timedelta(days=1), color="#fff9c4", alpha=0.35, label="Dia do evento")
        ax1.set_ylabel(ylabel_real, fontsize=10.5, fontweight="bold")
        ax1.set_title(titulo, fontsize=13, fontweight="bold", pad=8)
        ax1.grid(True, linestyle="--", alpha=0.45)
        ax1.legend(loc="upper right", frameon=True, fontsize=9)

        ax2.plot(df_a["timestamp"], df_a["mse_lstm"], color="#37474f", linewidth=1.4, label="MSE LSTM-AE")
        anom_pts = df_a[df_a["alerta_lstm_p95"] == 1]
        ax2.scatter(anom_pts["timestamp"], anom_pts["mse_lstm"], color="#c62828", s=18, zorder=5, label="Alerta > P95")
        ax2.axhline(p95, color="#f9a825", linestyle="--", linewidth=1.6, label=f"Limiar P95 ({p95:.4f})")
        ax2.axhline(p99, color="#c62828", linestyle="-", linewidth=1.6, label=f"Limiar P99 ({p99:.4f})")
        ax2.set_ylabel("MSE de Reconstrução", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Data / Hora", fontsize=10.5, fontweight="bold")
        if df_a["mse_lstm"].max() > 15 * p99:
            ax2.set_yscale("log")
            ax2.set_ylabel("MSE de Reconstrução (log)", fontsize=10.5, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.45)
        ax2.legend(loc="upper right", frameon=True, fontsize=9)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
        plt.xticks(rotation=20)

        plt.tight_layout()
        nome_fig = f"05_timeline_{predio}_{data_str}.png"
        fig.savefig(os.path.join(pasta_graficos, nome_fig), bbox_inches="tight", dpi=dpi)
        fig.clf()
        plt.close(fig)
        print(f"  ✅ Timeline salva: {nome_fig}")

    # ------------------------------------------------------------------
    # GRÁFICO 6: Atribuição de Causa-Raiz por Canal (MSE_j) nos Eventos
    # ------------------------------------------------------------------
    if df_auditoria_eda is not None and not df_auditoria_eda.empty:
        df_val_ev = df_auditoria_eda[df_auditoria_eda["Janelas_Dia"] > 0].copy()
        if not df_val_ev.empty:
            df_val_ev["Rotulo"] = (
                df_val_ev["Predio"] + " | " + df_val_ev["Data"] + " (" + df_val_ev["Categoria_EDA"] + ")"
            )
            fig, ax = plt.subplots(figsize=(13.5, max(6.5, 0.38 * len(df_val_ev))))
            left = np.zeros(len(df_val_ev))
            y_pos = np.arange(len(df_val_ev))

            for c in COLUNAS_GRUPO_A:
                col_pct = f"pct_{c}"
                vals = df_val_ev[col_pct].fillna(0).values
                ax.barh(
                    y_pos,
                    vals,
                    left=left,
                    color=CORES_CANAIS[c],
                    label=NOMES_CANAIS_CURTOS[c],
                    height=0.72,
                )
                left += vals

            ax.set_yticks(y_pos)
            ax.set_yticklabels(df_val_ev["Rotulo"], fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Contribuição Percentual no Erro de Reconstrução (% do MSE)", fontsize=10.5, fontweight="bold")
            ax.set_title(
                "Atribuição de Causa-Raiz por Canal Elétrico (MSE_j) nos Eventos Catalogados da EDA",
                fontsize=13,
                fontweight="bold",
                pad=12,
            )
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False, fontsize=9.5)
            ax.grid(True, axis="x", linestyle="--", alpha=0.45)
            plt.tight_layout()
            c6 = os.path.join(pasta_graficos, "06_atribuicao_canais_eventos_eda.png")
            fig.savefig(c6, bbox_inches="tight", dpi=dpi)
            fig.clf()
            plt.close(fig)
            print(f"  ✅ Gráfico de atribuição por canal salvo: {c6}")

    # ------------------------------------------------------------------
    # GRÁFICO 7: Painéis Sincronizados do Campus (7 Prédios)
    # ------------------------------------------------------------------
    dias_campus = [
        ("2026-04-17", "Painel Sincronizado do Campus (17/04/2026) — Distúrbio Sistêmico de Tensão"),
        ("2025-11-09", "Painel Sincronizado do Campus (09/11/2025) — Evento Extraordinário Dominical"),
        ("2026-03-30", "Painel Sincronizado do Campus (30/03/2026) — Falha Local Isolada no CCET"),
    ]

    for data_str, titulo_campus in dias_campus:
        d_ini = pd.Timestamp(data_str)
        d_fim = d_ini + pd.Timedelta(days=1)

        fig, axes = plt.subplots(len(predios), 1, figsize=(13.5, 10.5), sharex=True)
        for ax, p in zip(axes, predios):
            arq_an = os.path.join(pasta_resultados, f"{p}_anomalias_T{T}.csv")
            ax.set_ylabel(p, fontsize=10, fontweight="bold", rotation=0, labelpad=28, va="center")
            if not os.path.exists(arq_an):
                ax.text(0.5, 0.5, "Sem dados", ha="center", va="center", transform=ax.transAxes, color="gray")
                continue

            df_a = pd.read_csv(arq_an, usecols=["timestamp", "mse_lstm", "alerta_lstm_p95"], low_memory=False)
            df_a["timestamp"] = pd.to_datetime(df_a["timestamp"])
            sub = df_a[(df_a["timestamp"] >= d_ini) & (df_a["timestamp"] < d_fim)]

            if sub.empty:
                ax.text(0.5, 0.5, "Offline / Sem janelas válidas", ha="center", va="center", transform=ax.transAxes, color="gray", fontsize=9)
                ax.grid(True, linestyle="--", alpha=0.35)
                continue

            p95 = float(limiares[p]["P95"])
            ratio = sub["mse_lstm"] / max(p95, 1e-12)
            ax.plot(sub["timestamp"], ratio, color="#1565c0", linewidth=1.3)
            ax.axhline(1.0, color="#c62828", linestyle="--", linewidth=1.2)
            acima = sub[ratio > 1.0]
            if not acima.empty:
                ax.scatter(acima["timestamp"], ratio.loc[acima.index], color="#c62828", s=14, zorder=5)
            ax.set_ylim(0, max(2.2, float(ratio.quantile(0.995)) * 1.25))
            ax.grid(True, linestyle="--", alpha=0.4)

        axes[-1].set_xlabel("Hora do Dia (MSE normalizado pelo limiar P95 de cada prédio; linha vermelha = 1,0× P95)", fontsize=10, fontweight="bold")
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        fig.suptitle(titulo_campus, fontsize=13.5, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        c7 = os.path.join(pasta_graficos, f"07_painel_campus_{data_str}.png")
        fig.savefig(c7, bbox_inches="tight", dpi=dpi)
        fig.clf()
        plt.close(fig)
        print(f"  ✅ Painel sincronizado salvo: {c7}")

    gc.collect()
    print("\n🎉 TODOS OS GRÁFICOS FINAIS DO CAPÍTULO 7 FORAM GERADOS!")