import os
import gc
import time
import json
import shutil
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.ensemble import IsolationForest

from Modelagem_Funcions.modelos_pytorch import (
    LSTMAutoencoder,
    treinar_modelo_duas_fases,
    calcular_erros_em_lote,
    _avaliar_eventos_eda,
)


def _extrair_features_tabulares_janela(X, n_canais_A=7):
    """
    Resume cada janela 3D (N, T, 16) em um vetor tabular (N, 37) para o Isolation Forest:
      - Para os 7 canais elétricos (Grupo A): média, desvio-padrão, mínimo e máximo na janela (28 features).
      - Para os 9 canais de contexto (Grupo B): instante final da janela (9 features).
    """
    if len(X) == 0:
        return np.empty((0, n_canais_A * 4 + (X.shape[2] - n_canais_A)), dtype=np.float32)

    X_a = X[:, :, :n_canais_A]
    f_mean = X_a.mean(axis=1)
    f_std = X_a.std(axis=1)
    f_min = X_a.min(axis=1)
    f_max = X_a.max(axis=1)
    f_ctx = X[:, -1, n_canais_A:]
    return np.concatenate([f_mean, f_std, f_min, f_max, f_ctx], axis=1).astype(np.float32)


def _indice_jaccard(mask_a, mask_b):
    """Calcula a concordância de Jaccard |A ∩ B| / |A ∪ B| entre dois vetores booleanos."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    uniao = int(np.sum(a | b))
    if uniao == 0:
        return 0.0
    inter = int(np.sum(a & b))
    return float(inter / uniao)


def _aplicar_limiar_regime(mse_arr, perfis_arr, limiares_dict, nivel="P95"):
    """
    Aplica limiar separado por regime (Letivo vs. Não-Letivo) quando disponível na validação,
    usando o limiar global como fallback caso algum regime tenha poucas janelas.
    """
    lim_global = float(limiares_dict[nivel])
    reg_dict = limiares_dict.get("limiares_por_regime", {})
    lim_letivo = float(reg_dict.get("Letivo", {}).get(nivel, lim_global))
    lim_nao_letivo = float(reg_dict.get("Nao_Letivo", {}).get(nivel, lim_global))

    limiar_por_janela = np.where(perfis_arr == "L", lim_letivo, lim_nao_letivo)
    return (mse_arr > limiar_por_janela).astype(np.int8)


def _plotar_distribuicao_mse(mse_val, mse_test, limiares, predio, caminho_saida, dpi=300):
    """Gráfico 4 do roteiro: distribuição do MSE (escala log) com limiares P90, P95 e P99."""
    fig, ax = plt.subplots(figsize=(11, 4.6))

    # Recorte visual no P99.8 apenas para o histograma não ficar esmagado por um único spike
    teto_plot = max(
        float(np.percentile(mse_val, 99.8)) if len(mse_val) else 1.0,
        float(limiares["P99"]) * 2.0,
    )
    vals_v = np.clip(mse_val, 0, teto_plot)
    vals_t = np.clip(mse_test, 0, teto_plot)

    ax.hist(vals_v, bins=70, density=True, alpha=0.55, color="#1565c0", label="Validação (Calibração)")
    ax.hist(vals_t, bins=70, density=True, alpha=0.45, color="#ef6c00", label="Teste Cronológico (25% finais)")

    ax.axvline(limiares["P90"], color="#2e7d32", linestyle="--", linewidth=1.6, label=f"P90 ({limiares['P90']:.4f})")
    ax.axvline(limiares["P95"], color="#f9a825", linestyle="--", linewidth=1.8, label=f"P95 ({limiares['P95']:.4f})")
    ax.axvline(limiares["P99"], color="#c62828", linestyle="-", linewidth=2.0, label=f"P99 ({limiares['P99']:.4f})")

    ax.set_yscale("log")
    ax.set_title(f"Distribuição do Erro de Reconstrução (MSE) e Limiares — {predio} (LSTM-AE | T=12)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("MSE por Janela (escala RobustScaler; cauda recortada em P99.8 para visualização)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Densidade (escala log)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    gc.collect()


def _recarregar_lstm_ae(pasta_modelo_lstm):
    """Recarrega o LSTM-AE salvo em disco usando config_e_metadados.json e modelo_pesos.pt."""
    with open(os.path.join(pasta_modelo_lstm, "config_e_metadados.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(pasta_modelo_lstm, "limiares.json"), "r", encoding="utf-8") as f:
        limiares = json.load(f)

    meta = cfg["metadados_split"]
    modelo = LSTMAutoencoder(
        n_in=int(meta["n_canais_total"]),
        n_out=int(meta["n_canais_A"]),
        hidden_dim=int(cfg["hidden_dim"]),
        latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg["dropout"]),
    )
    estado = torch.load(
        os.path.join(pasta_modelo_lstm, "modelo_pesos.pt"),
        map_location="cpu",
        weights_only=True,
    )
    modelo.load_state_dict(estado)
    modelo.eval()
    return modelo, cfg, limiares


def treinar_iforest_predio(
    predio,
    T,
    X_train,
    X_val,
    X_test,
    meta_split,
    caminho_scaler,
    pasta_modelos="modelos_treinados",
    versao="v1",
    n_estimators=150,
    seed=42,
):
    """
    Treina o baseline Isolation Forest exclusivamente sobre X_train (tabular por janela),
    calibra P90/P95/P99 sobre X_val e persiste os artefatos na pasta do prédio.
    """
    t0 = time.time()
    n_canais_A = int(meta_split["n_canais_A"])

    X_tr_tab = _extrair_features_tabulares_janela(X_train, n_canais_A=n_canais_A)
    X_va_tab = _extrair_features_tabulares_janela(X_val, n_canais_A=n_canais_A)
    X_te_tab = _extrair_features_tabulares_janela(X_test, n_canais_A=n_canais_A)

    iforest = IsolationForest(
        n_estimators=n_estimators,
        max_samples="auto",
        contamination="auto",
        random_state=seed,
        n_jobs=2,
    )
    iforest.fit(X_tr_tab)

    # Inverte o sinal de decision_function para que MAIOR score = MAIOR anomalia (igual ao MSE)
    score_tr = (-iforest.decision_function(X_tr_tab)).astype(np.float32)
    score_va = (-iforest.decision_function(X_va_tab)).astype(np.float32)
    score_te = (-iforest.decision_function(X_te_tab)).astype(np.float32)

    lim_if = {
        "P90": float(np.percentile(score_va, 90)),
        "P95": float(np.percentile(score_va, 95)),
        "P99": float(np.percentile(score_va, 99)),
    }

    pasta_if = os.path.join(pasta_modelos, predio, f"iforest_T{T}_{versao}")
    os.makedirs(pasta_if, exist_ok=True)

    joblib.dump(iforest, os.path.join(pasta_if, "modelo_iforest.joblib"))
    if os.path.exists(caminho_scaler):
        shutil.copy2(caminho_scaler, os.path.join(pasta_if, "scaler_eletrico.joblib"))

    cfg_if = {
        "predio": predio,
        "tipo_modelo": "isolation_forest",
        "T": int(T),
        "n_estimators": int(n_estimators),
        "n_features_tabulares": int(X_tr_tab.shape[1]),
        "seed": int(seed),
        "metadados_split": meta_split,
    }
    with open(os.path.join(pasta_if, "config_e_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_if, f, indent=2, ensure_ascii=False)
    with open(os.path.join(pasta_if, "limiares.json"), "w", encoding="utf-8") as f:
        json.dump(lim_if, f, indent=2, ensure_ascii=False)

    tempo_s = round(time.time() - t0, 1)
    del X_tr_tab, X_va_tab, X_te_tab, iforest
    gc.collect()

    return score_tr, score_va, score_te, lim_if, tempo_s, pasta_if


def executar_treino_definitivo_7_predios(
    predios=("CCET", "PF", "CCH", "CCSO", "ODONTO", "IEE", "BIO"),
    T=12,
    pasta_datasets="tabelas_auxiliares/datasets_prontos",
    pasta_modelos="modelos_treinados",
    pasta_graficos="graficos_modelagem/04_treino_definitivo",
    pasta_resultados="resultados_anomalias",
    pasta_auxiliar="tabelas_auxiliares",
    hidden_dim=64,
    latent_dim=32,
    dropout=0.3,
    lr=1e-3,
    batch_size=128,
    max_epocas=100,
    patience=10,
    versao="v1",
    seed=42,
    pular_se_existir=True,
    dpi=300,
):
    """
    Executa em lote (1 prédio por vez na RAM) o pipeline definitivo da Etapa 7 + início da Etapa 8:
      1) Treina LSTM-AE em 2 fases (ou recarrega se `pular_se_existir=True` e já existir em disco).
      2) Treina baseline Isolation Forest nas mesmas janelas T=12.
      3) Calcula MSE global, MSE decomposto por canal (MSE_j), limiares globais e por regime,
         além do Índice de Jaccard (P90, P95, P99) entre LSTM-AE e Isolation Forest.
      4) Salva a tabela de anomalias completa de cada prédio em `resultados_anomalias/`
         para alimentar a Camada 3 (cruzamento do campus).
    """
    os.makedirs(pasta_graficos, exist_ok=True)
    os.makedirs(pasta_resultados, exist_ok=True)

    caminho_ev_eda = os.path.join(pasta_auxiliar, "eventos_eda_referencia.csv")
    df_ev_eda = pd.read_csv(caminho_ev_eda) if os.path.exists(caminho_ev_eda) else None
    resumos_finais = []

    print("=" * 75)
    print(f"ETAPA 7 — TREINO DEFINITIVO EM LOTE (7 PRÉDIOS | T={T} | LSTM-AE + IFOREST)")
    print("=" * 75)

    for predio in predios:
        pasta_dados = os.path.join(pasta_datasets, f"T{T}", predio)
        caminho_npz = os.path.join(pasta_dados, "dados_janelas.npz")
        caminho_meta = os.path.join(pasta_dados, "metadados_split.json")
        caminho_scaler = os.path.join(pasta_dados, "scaler_eletrico.joblib")

        if not os.path.exists(caminho_npz):
            print(f"❌ [{predio}] Dataset T={T} não encontrado em {caminho_npz}. Rode a preparação primeiro.")
            continue

        pasta_lstm = os.path.join(pasta_modelos, predio, f"lstm_ae_T{T}_{versao}")
        arquivo_pesos = os.path.join(pasta_lstm, "modelo_pesos.pt")
        arquivo_resumo_lstm = os.path.join(pasta_lstm, "resumo_metricas.json")

        # 1) Treino (ou recarga) do LSTM-AE definitivo
        if pular_se_existir and os.path.exists(arquivo_pesos) and os.path.exists(arquivo_resumo_lstm):
            print(f"\n♻️  [{predio}] LSTM-AE definitivo já salvo em {pasta_lstm}. Reaproveitando checkpoint...")
            with open(arquivo_resumo_lstm, "r", encoding="utf-8") as f:
                resumo_lstm = json.load(f)
        else:
            resumo_lstm = treinar_modelo_duas_fases(
                predio=predio,
                T=T,
                tipo_modelo="lstm_ae",
                pasta_datasets=pasta_datasets,
                pasta_modelos=pasta_modelos,
                pasta_graficos=pasta_graficos,
                caminho_eventos_eda=caminho_ev_eda,
                hidden_dim=hidden_dim,
                latent_dim=latent_dim,
                dropout=dropout,
                lr=lr,
                batch_size=batch_size,
                max_epocas=max_epocas,
                patience=patience,
                seed=seed,
                versao=versao,
                dpi=dpi,
            )

        # 2) Carrega tensores do prédio e modelo LSTM-AE salvo para inferência completa + MSE_j
        with open(caminho_meta, "r", encoding="utf-8") as f:
            meta_split = json.load(f)

        cols_A = meta_split["colunas_grupo_A"]
        n_canais_A = int(meta_split["n_canais_A"])

        dados = np.load(caminho_npz, allow_pickle=False)
        X_train = dados["X_train"].astype(np.float32)
        ts_train = dados["ts_train"]
        pf_train = dados["perfis_train"]
        X_val = dados["X_val"].astype(np.float32)
        ts_val = dados["ts_val"]
        pf_val = dados["perfis_val"]
        X_test = dados["X_test"].astype(np.float32)
        ts_test = dados["ts_test"]
        pf_test = dados["perfis_test"]
        dados.close()

        modelo_lstm, _, lim_lstm = _recarregar_lstm_ae(pasta_lstm)

        mse_tr, mse_c_tr = calcular_erros_em_lote(modelo_lstm, X_train, n_canais_A=n_canais_A)
        mse_va, mse_c_va = calcular_erros_em_lote(modelo_lstm, X_val, n_canais_A=n_canais_A)
        mse_te, mse_c_te = calcular_erros_em_lote(modelo_lstm, X_test, n_canais_A=n_canais_A)

        del modelo_lstm
        gc.collect()

        # 3) Treina baseline Isolation Forest nas mesmas janelas
        print(f"🌲 [{predio}] Treinando Isolation Forest baseline (T={T})...")
        sc_tr, sc_va, sc_te, lim_if, tempo_if, pasta_if = treinar_iforest_predio(
            predio=predio,
            T=T,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            meta_split=meta_split,
            caminho_scaler=caminho_scaler,
            pasta_modelos=pasta_modelos,
            versao=versao,
            seed=seed,
        )

        # 4) Concordância de Jaccard (no Teste inédito e na série completa)
        jac_te_90 = _indice_jaccard(mse_te > lim_lstm["P90"], sc_te > lim_if["P90"])
        jac_te_95 = _indice_jaccard(mse_te > lim_lstm["P95"], sc_te > lim_if["P95"])
        jac_te_99 = _indice_jaccard(mse_te > lim_lstm["P99"], sc_te > lim_if["P99"])

        mse_all = np.concatenate([mse_tr, mse_va, mse_te])
        mse_c_all = np.concatenate([mse_c_tr, mse_c_va, mse_c_te], axis=0)
        sc_all = np.concatenate([sc_tr, sc_va, sc_te])
        ts_all = np.concatenate([ts_train, ts_val, ts_test])
        pf_all = np.concatenate([pf_train, pf_val, pf_test])
        split_all = np.concatenate([
            np.full(len(ts_train), "Treino", dtype="<U9"),
            np.full(len(ts_val), "Validacao", dtype="<U9"),
            np.full(len(ts_test), "Teste", dtype="<U9"),
        ])

        jac_all_95 = _indice_jaccard(mse_all > lim_lstm["P95"], sc_all > lim_if["P95"])

        # Event Recall do Isolation Forest (para comparar direto com o LSTM-AE)
        _, _, _, if_rec_p95, if_rec_p99, _ = _avaliar_eventos_eda(
            df_ev_eda, predio, ts_all, sc_all, lim_if["P95"], lim_if["P99"]
        )

        # 5) Monta tabela completa de anomalias + atribuição por canal (MSE_j) para Camada 3
        df_out = pd.DataFrame({
            "timestamp": ts_all,
            "predio": predio,
            "split": split_all,
            "perfil_dia": pf_all,
            "mse_lstm": mse_all.astype(np.float32),
            "score_iforest": sc_all.astype(np.float32),
            "alerta_lstm_p90": (mse_all > lim_lstm["P90"]).astype(np.int8),
            "alerta_lstm_p95": (mse_all > lim_lstm["P95"]).astype(np.int8),
            "alerta_lstm_p99": (mse_all > lim_lstm["P99"]).astype(np.int8),
            "alerta_lstm_p95_regime": _aplicar_limiar_regime(mse_all, pf_all, lim_lstm, "P95"),
            "alerta_lstm_p99_regime": _aplicar_limiar_regime(mse_all, pf_all, lim_lstm, "P99"),
            "alerta_iforest_p95": (sc_all > lim_if["P95"]).astype(np.int8),
            "alerta_iforest_p99": (sc_all > lim_if["P99"]).astype(np.int8),
        })
        df_out["concordancia_p95"] = (
            (df_out["alerta_lstm_p95"] == 1) & (df_out["alerta_iforest_p95"] == 1)
        ).astype(np.int8)

        # Decomposição por canal (MSE_j) e canal dominante
        for j, col in enumerate(cols_A):
            df_out[f"mse_{col}"] = mse_c_all[:, j].astype(np.float32)

        idx_dom = np.argmax(mse_c_all, axis=1)
        df_out["canal_dominante"] = np.array(cols_A)[idx_dom]
        soma_canais = np.maximum(mse_c_all.sum(axis=1), 1e-12)
        df_out["pct_canal_dominante"] = np.round(
            100.0 * mse_c_all[np.arange(len(mse_c_all)), idx_dom] / soma_canais, 1
        )

        caminho_anomalias = os.path.join(pasta_resultados, f"{predio}_anomalias_T{T}.csv")
        df_out.to_csv(caminho_anomalias, index=False)

        # Gráfico 4: distribuição do MSE com P90/P95/P99
        _plotar_distribuicao_mse(
            mse_val=mse_va,
            mse_test=mse_te,
            limiares=lim_lstm,
            predio=predio,
            caminho_saida=os.path.join(pasta_graficos, f"distribuicao_mse_{predio}_T{T}.png"),
            dpi=dpi,
        )

        # Atualiza resumo de métricas do prédio com dados do Isolation Forest e Jaccard
        resumo_completo = dict(resumo_lstm)
        resumo_completo.update({
            "Alerta_Teste_Regime_P95_%": round(float(100.0 * df_out.loc[df_out["split"] == "Teste", "alerta_lstm_p95_regime"].mean()), 2),
            "IForest_Recall_EDA_P95_%": round(if_rec_p95, 1) if not np.isnan(if_rec_p95) else None,
            "IForest_Recall_EDA_P99_%": round(if_rec_p99, 1) if not np.isnan(if_rec_p99) else None,
            "IForest_Alerta_Teste_P95_%": round(float(100.0 * np.mean(sc_te > lim_if["P95"])), 2),
            "Jaccard_Teste_P90": round(jac_te_90, 4),
            "Jaccard_Teste_P95": round(jac_te_95, 4),
            "Jaccard_Teste_P99": round(jac_te_99, 4),
            "Jaccard_Total_P95": round(jac_all_95, 4),
            "Tempo_IForest_s": tempo_if,
            "Arquivo_Anomalias": caminho_anomalias,
        })
        with open(os.path.join(pasta_if, "resumo_metricas.json"), "w", encoding="utf-8") as f:
            json.dump(resumo_completo, f, indent=2, ensure_ascii=False)

        resumos_finais.append(resumo_completo)

        print(
            f"   ✅ [{predio}] Concluído | Jaccard Teste (P95): {jac_te_95:.3f} "
            f"| Jaccard Total (P95): {jac_all_95:.3f} | IForest Recall P95: {resumo_completo['IForest_Recall_EDA_P95_%']}% "
            f"| Anomalias salvas: {caminho_anomalias}"
        )

        del X_train, X_val, X_test, mse_tr, mse_va, mse_te, mse_c_tr, mse_c_va, mse_c_te
        del sc_tr, sc_va, sc_te, mse_all, mse_c_all, sc_all, df_out
        gc.collect()

    df_resumo_7 = pd.DataFrame(resumos_finais)
    caminho_tab = os.path.join(pasta_resultados, f"resumo_metricas_7_predios_T{T}.csv")
    df_resumo_7.to_csv(caminho_tab, index=False)

    # Gráfico consolidado de concordância de Jaccard nos 7 prédios
    if not df_resumo_7.empty:
        fig, ax = plt.subplots(figsize=(12.5, 5.0))
        sub_j = df_resumo_7.set_index("Predio")[["Jaccard_Teste_P90", "Jaccard_Teste_P95", "Jaccard_Teste_P99"]]
        sub_j.columns = ["P90 (Amplo)", "P95 (Principal)", "P99 (Estrito)"]
        sub_j.plot(kind="bar", ax=ax, color=["#2e7d32", "#1565c0", "#c62828"], width=0.72)
        ax.set_title(
            f"Concordância entre LSTM-AE e Isolation Forest (Índice de Jaccard no Teste | T={T})",
            fontsize=13,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Prédio / Medidor", fontsize=11, fontweight="bold")
        ax.set_ylabel("Índice de Jaccard", fontsize=11, fontweight="bold")
        ax.set_ylim(0, min(1.0, float(sub_j.values.max()) * 1.25 + 0.05))
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.legend(title="Limiar Operacional", frameon=True)
        plt.xticks(rotation=0)
        plt.tight_layout()
        c_jac = os.path.join(pasta_graficos, f"00_concordancia_jaccard_7_predios_T{T}.png")
        fig.savefig(c_jac, bbox_inches="tight", dpi=dpi)
        fig.clf()
        plt.close(fig)
        gc.collect()
        print(f"\n📊 Gráfico de Jaccard salvo: {c_jac}")

    print(f"📄 Tabela consolidada dos 7 prédios salva em: {caminho_tab}")
    return df_resumo_7


def smoke_test_persistencia(
    predios=("CCET", "PF", "CCH", "CCSO", "ODONTO", "IEE", "BIO"),
    T=12,
    versao="v1",
    pasta_datasets="tabelas_auxiliares/datasets_prontos",
    pasta_modelos="modelos_treinados",
    pasta_resultados="resultados_anomalias",
):
    """
    Checklist final da Etapa 10: recarrega pesos (.pt), scaler (.joblib) e limiares (.json)
    do disco e confirma reprodução idêntica do MSE nas primeiras 256 janelas do Teste.
    """
    print("=" * 72)
    print("ETAPA 10 — SMOKE TEST DE PERSISTÊNCIA E REPRODUTIBILIDADE")
    print("=" * 72)

    linhas = []
    for predio in predios:
        pasta_lstm = os.path.join(pasta_modelos, predio, f"lstm_ae_T{T}_{versao}")
        caminho_npz = os.path.join(pasta_datasets, f"T{T}", predio, "dados_janelas.npz")
        caminho_csv = os.path.join(pasta_resultados, f"{predio}_anomalias_T{T}.csv")

        arquivos_obrigatorios = [
            "modelo_pesos.pt",
            "scaler_eletrico.joblib",
            "config_e_metadados.json",
            "limiares.json",
            "historico_treino.csv",
            "resumo_metricas.json",
        ]
        faltando = [a for a in arquivos_obrigatorios if not os.path.exists(os.path.join(pasta_lstm, a))]

        if faltando:
            linhas.append({"Predio": predio, "Arquivos_OK": False, "Diff_Max_MSE": np.nan, "Status": f"Faltando: {faltando}"})
            continue

        modelo, cfg, _ = _recarregar_lstm_ae(pasta_lstm)
        n_a = int(cfg["metadados_split"]["n_canais_A"])

        dados = np.load(caminho_npz, allow_pickle=False)
        X_amostra = dados["X_test"][:256].astype(np.float32)
        dados.close()

        mse_recalc, _ = calcular_erros_em_lote(modelo, X_amostra, n_canais_A=n_a)

        df_salvo = pd.read_csv(caminho_csv, usecols=["split", "mse_lstm"])
        mse_salvo = df_salvo[df_salvo["split"] == "Teste"]["mse_lstm"].values[: len(mse_recalc)]
        diff_max = float(np.max(np.abs(mse_recalc - mse_salvo))) if len(mse_recalc) else 0.0
        ok = diff_max < 1e-5

        linhas.append({
            "Predio": predio,
            "Arquivos_OK": True,
            "Diff_Max_MSE": round(diff_max, 8),
            "Status": "APROVADO" if ok else "DIVERGENTE",
        })

        del modelo, X_amostra, df_salvo
        gc.collect()

    return pd.DataFrame(linhas)