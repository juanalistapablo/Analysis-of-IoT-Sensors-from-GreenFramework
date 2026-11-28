import os
import gc
import time
import json
import copy
import shutil
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Configura threads para evitar gargalo de CPU no WSL2
torch.set_num_threads(min(4, os.cpu_count() or 2))


def fixar_semente(seed=42):
    """Garante reprodutibilidade científica entre execuções."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# ARQUITETURAS PYTORCH (GRUPO A + B NA ENTRADA -> APENAS GRUPO A NA SAÍDA)
# ==============================================================================
class LSTMAutoencoder(nn.Module):
    def __init__(self, n_in=16, n_out=7, hidden_dim=64, latent_dim=32, dropout=0.3):
        super().__init__()
        self.n_out = n_out
        self.encoder_lstm = nn.LSTM(
            input_size=n_in,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.drop_enc = nn.Dropout(dropout)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)

        self.decoder_lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.drop_dec = nn.Dropout(dropout)
        self.to_out = nn.Linear(hidden_dim, n_out)

    def forward(self, x):
        seq_len = x.size(1)
        _, (h_n, _) = self.encoder_lstm(x)
        h_last = self.drop_enc(h_n[-1])
        z = torch.tanh(self.to_latent(h_last))

        z_seq = z.unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder_lstm(z_seq)
        dec_out = self.drop_dec(dec_out)
        return self.to_out(dec_out)


class StandardAutoencoder(nn.Module):
    """Baseline denso (MLP) para comparação direta na ablação (Oyedeji & Olukanmi, 2026)."""

    def __init__(self, seq_len, n_in=16, n_out=7, hidden_dim=128, latent_dim=32, dropout=0.3):
        super().__init__()
        self.seq_len = seq_len
        self.n_out = n_out
        dim_in = seq_len * n_in
        dim_out = seq_len * n_out

        self.encoder = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim_out),
        )

    def forward(self, x):
        bsz = x.size(0)
        z = self.encoder(x.reshape(bsz, -1))
        out = self.decoder(z)
        return out.reshape(bsz, self.seq_len, self.n_out)


def _criar_modelo(tipo_modelo, seq_len, n_in, n_out, hidden_dim, latent_dim, dropout):
    if tipo_modelo == "lstm_ae":
        return LSTMAutoencoder(
            n_in=n_in,
            n_out=n_out,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            dropout=dropout,
        )
    if tipo_modelo == "standard_ae":
        return StandardAutoencoder(
            seq_len=seq_len,
            n_in=n_in,
            n_out=n_out,
            hidden_dim=max(128, hidden_dim * 2),
            latent_dim=latent_dim,
            dropout=dropout,
        )
    raise ValueError(f"tipo_modelo inválido: '{tipo_modelo}'. Use 'lstm_ae' ou 'standard_ae'.")


# ==============================================================================
# UTILITÁRIOS DE TREINO, INFERÊNCIA EM LOTE E FILTRO ESTRATIFICADO 80%
# ==============================================================================
def _treinar_uma_fase(
    modelo,
    X_train,
    X_val,
    n_canais_A=7,
    criterio_nome="huber",
    lr=1e-3,
    batch_size=128,
    max_epocas=60,
    patience=8,
    fase_id=1,
):
    """Treina 1 fase em mini-lotes na CPU com Early Stopping e gradient clipping."""
    criterio = nn.HuberLoss(delta=2.0) if criterio_nome == "huber" else nn.MSELoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=lr)

    ds_tr = TensorDataset(torch.from_numpy(X_train))
    ds_va = TensorDataset(torch.from_numpy(X_val))

    # num_workers=0 evita duplicar memória no WSL2
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0)
    loader_va = DataLoader(ds_va, batch_size=max(256, batch_size * 2), shuffle=False, num_workers=0)

    melhor_val_loss = float("inf")
    melhor_val_mse = float("inf")
    melhor_estado = copy.deepcopy(modelo.state_dict())
    melhor_epoca = 0
    sem_melhora = 0
    historico = []

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        soma_tr_loss = 0.0
        n_tr = 0

        for (bx,) in loader_tr:
            alvo = bx[:, :, :n_canais_A]
            otimizador.zero_grad(set_to_none=True)
            pred = modelo(bx)
            loss = criterio(pred, alvo)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            otimizador.step()

            bsz = bx.size(0)
            soma_tr_loss += float(loss.item()) * bsz
            n_tr += bsz

        train_loss = soma_tr_loss / max(1, n_tr)

        # Avaliação no conjunto de validação fixo (registra loss da fase e MSE padrão)
        modelo.eval()
        soma_va_loss = 0.0
        soma_va_mse = 0.0
        n_va = 0

        with torch.no_grad():
            for (bx,) in loader_va:
                alvo = bx[:, :, :n_canais_A]
                pred = modelo(bx)
                l_va = criterio(pred, alvo)
                mse_va = torch.mean((pred - alvo) ** 2)

                bsz = bx.size(0)
                soma_va_loss += float(l_va.item()) * bsz
                soma_va_mse += float(mse_va.item()) * bsz
                n_va += bsz

        val_loss = soma_va_loss / max(1, n_va)
        val_mse = soma_va_mse / max(1, n_va)

        historico.append({
            "fase": fase_id,
            "epoca": epoca,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mse": val_mse,
        })

        if val_loss < melhor_val_loss - 1e-6:
            melhor_val_loss = val_loss
            melhor_val_mse = val_mse
            melhor_epoca = epoca
            melhor_estado = copy.deepcopy(modelo.state_dict())
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= patience:
                break

    modelo.load_state_dict(melhor_estado)
    del ds_tr, ds_va, loader_tr, loader_va
    gc.collect()

    return modelo, historico, melhor_epoca, melhor_val_loss, melhor_val_mse


def calcular_erros_em_lote(modelo, X, n_canais_A=7, batch_size=512):
    """
    Calcula o MSE global por janela (N,) e o MSE decomposto por canal (N, n_canais_A)
    em lotes para manter o pico de RAM mínimo.
    """
    if len(X) == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0, n_canais_A), dtype=np.float32)

    modelo.eval()
    mses_globais = []
    mses_canais = []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            bx = torch.from_numpy(X[i : i + batch_size])
            alvo = bx[:, :, :n_canais_A]
            pred = modelo(bx)
            sq_err = (pred - alvo) ** 2  # (B, T, n_canais_A)

            # MSE por canal (média no tempo T) e MSE global da janela (média em T e canais)
            mse_canal = sq_err.mean(dim=1).numpy().astype(np.float32)
            mse_win = mse_canal.mean(axis=1).astype(np.float32)

            mses_canais.append(mse_canal)
            mses_globais.append(mse_win)

    return np.concatenate(mses_globais, axis=0), np.concatenate(mses_canais, axis=0)


def _filtrar_80_estratificado(erros, perfis, frac_manter=0.80):
    """
    Mantém os `frac_manter` (80%) menores erros dentro de cada perfil do calendário UFMA,
    evitando que feriados/férias/fins de semana sejam apagados pelo corte global.
    """
    mask = np.zeros(len(erros), dtype=bool)
    for p in np.unique(perfis):
        idx_p = np.where(perfis == p)[0]
        if len(idx_p) == 0:
            continue
        k = max(1, int(np.ceil(len(idx_p) * frac_manter)))
        ordem = np.argsort(erros[idx_p])
        mask[idx_p[ordem[:k]]] = True
    return mask


def _avaliar_eventos_eda(df_eventos_eda, predio, ts_all, mse_all, p95, p99):
    """
    Calcula Event Recall (P95 e P99) e razão sinal-ruído (SNR = pico MSE / P95)
    sobre os eventos de Camada_2 catalogados na EDA que possuem janelas válidas.
    """
    if df_eventos_eda is None or df_eventos_eda.empty or len(ts_all) == 0:
        return 0, 0, 0, np.nan, np.nan, np.nan

    ev_pred = df_eventos_eda[
        (df_eventos_eda["predio"] == predio) & (df_eventos_eda["camada"] == "Camada_2")
    ]
    if ev_pred.empty:
        return 0, 0, 0, np.nan, np.nan, np.nan

    dias_arr = np.array([t[:10] for t in ts_all])
    avaliados = 0
    pegos_p95 = 0
    pegos_p99 = 0
    snrs = []

    for _, ev in ev_pred.iterrows():
        mask_dia = dias_arr == ev["data"]
        if not mask_dia.any():
            continue
        avaliados += 1
        pico_dia = float(np.max(mse_all[mask_dia]))
        if pico_dia > p95:
            pegos_p95 += 1
        if pico_dia > p99:
            pegos_p99 += 1
        if p95 > 0:
            snrs.append(pico_dia / p95)

    recall_p95 = (100.0 * pegos_p95 / avaliados) if avaliados > 0 else np.nan
    recall_p99 = (100.0 * pegos_p99 / avaliados) if avaliados > 0 else np.nan
    snr_mediana = float(np.median(snrs)) if snrs else np.nan
    return avaliados, pegos_p95, pegos_p99, recall_p95, recall_p99, snr_mediana


def _plotar_curvas_aprendizado(df_hist, titulo, caminho_saida, dpi=300):
    """Salva o gráfico comparativo das curvas de perda (Fase 1 vs Fase 2)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, fase, nome_loss in zip(axes, [1, 2], ["Huber Loss", "MSE Loss"]):
        sub = df_hist[df_hist["fase"] == fase]
        if sub.empty:
            continue
        ax.plot(sub["epoca"], sub["train_loss"], label=f"Treino ({nome_loss})", linewidth=2, color="#1565c0")
        ax.plot(sub["epoca"], sub["val_loss"], label=f"Validação ({nome_loss})", linewidth=2, color="#ef6c00")
        ax.set_title(f"Fase {fase} — Convergência ({nome_loss})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Época", fontsize=10, fontweight="bold")
        ax.set_ylabel("Loss", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(frameon=True, fontsize=9.5)

    fig.suptitle(titulo, fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(caminho_saida, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    gc.collect()


# ==============================================================================
# PIPELINE COMPLETO DE 1 EXPERIMENTO (2 FASES + PERSISTÊNCIA ETAPA 10)
# ==============================================================================
def treinar_modelo_duas_fases(
    predio,
    T,
    tipo_modelo="lstm_ae",
    pasta_datasets="tabelas_auxiliares/datasets_prontos",
    pasta_modelos="modelos_treinados",
    pasta_graficos="graficos_modelagem/03_ablacao",
    caminho_eventos_eda="tabelas_auxiliares/eventos_eda_referencia.csv",
    hidden_dim=64,
    latent_dim=32,
    dropout=0.3,
    lr=1e-3,
    batch_size=128,
    max_epocas=60,
    patience=8,
    frac_filtro_fase1=0.80,
    seed=42,
    versao="v1",
    dpi=300,
):
    """
    Treina um modelo (LSTM-AE ou Standard AE) em duas fases para 1 prédio e 1 tamanho T,
    salva os 6 artefatos fechados da Etapa 10 e retorna o resumo de métricas.
    """
    t0 = time.time()
    fixar_semente(seed)

    pasta_dados = os.path.join(pasta_datasets, f"T{T}", predio)
    caminho_npz = os.path.join(pasta_dados, "dados_janelas.npz")
    caminho_meta = os.path.join(pasta_dados, "metadados_split.json")
    caminho_scaler = os.path.join(pasta_dados, "scaler_eletrico.joblib")

    if not os.path.exists(caminho_npz):
        raise FileNotFoundError(f"Dataset não encontrado: {caminho_npz}")

    with open(caminho_meta, "r", encoding="utf-8") as f:
        meta_split = json.load(f)

    n_canais_A = int(meta_split["n_canais_A"])
    n_canais_total = int(meta_split["n_canais_total"])
    cols_A = meta_split["colunas_grupo_A"]

    # Carrega tensores float32 do disco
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

    print(
        f"\n🧠 [{predio} | {tipo_modelo.upper()} | T={T}] "
        f"Treino={len(X_train)} | Val={len(X_val)} | Teste={len(X_test)}"
    )

    # ---- FASE 1: Huber Loss (proteção contra extremos) ----
    modelo_f1 = _criar_modelo(
        tipo_modelo, T, n_canais_total, n_canais_A, hidden_dim, latent_dim, dropout
    )
    modelo_f1, hist_f1, ep_f1, _, val_mse_f1 = _treinar_uma_fase(
        modelo_f1,
        X_train,
        X_val,
        n_canais_A=n_canais_A,
        criterio_nome="huber",
        lr=lr,
        batch_size=batch_size,
        max_epocas=max_epocas,
        patience=patience,
        fase_id=1,
    )
    print(f"   • Fase 1 concluída (época {ep_f1}) | Val MSE (fixo): {val_mse_f1:.6f}")

    # Calcula MSE da Fase 1 no Treino e aplica filtro estratificado dos 80% menores erros
    mse_tr_f1, _ = calcular_erros_em_lote(modelo_f1, X_train, n_canais_A=n_canais_A)
    mask_limpo = _filtrar_80_estratificado(mse_tr_f1, pf_train, frac_manter=frac_filtro_fase1)
    corte_80_global = float(np.max(mse_tr_f1[mask_limpo])) if mask_limpo.any() else float(np.percentile(mse_tr_f1, 80))

    X_train_limpo = X_train[mask_limpo]
    del modelo_f1, mse_tr_f1
    gc.collect()

    # ---- FASE 2: Reinicialização total dos pesos + MSE Loss nos 80% limpos ----
    fixar_semente(seed + 100)
    modelo_f2 = _criar_modelo(
        tipo_modelo, T, n_canais_total, n_canais_A, hidden_dim, latent_dim, dropout
    )
    modelo_f2, hist_f2, ep_f2, _, val_mse_f2 = _treinar_uma_fase(
        modelo_f2,
        X_train_limpo,
        X_val,
        n_canais_A=n_canais_A,
        criterio_nome="mse",
        lr=lr,
        batch_size=batch_size,
        max_epocas=max_epocas,
        patience=patience,
        fase_id=2,
    )
    del X_train_limpo
    gc.collect()

    print(f"   • Fase 2 concluída (época {ep_f2}) | Val MSE (fixo): {val_mse_f2:.6f}")

    # ---- INFERÊNCIA EM LOTE (CALIBRAÇÃO DE LIMIARES NA VALIDAÇÃO + AVALIAÇÃO) ----
    mse_tr, _ = calcular_erros_em_lote(modelo_f2, X_train, n_canais_A=n_canais_A)
    mse_va, mse_va_canais = calcular_erros_em_lote(modelo_f2, X_val, n_canais_A=n_canais_A)
    mse_te, _ = calcular_erros_em_lote(modelo_f2, X_test, n_canais_A=n_canais_A)

    # Limiares globais sobre o conjunto de validação fixo
    p90 = float(np.percentile(mse_va, 90))
    p95 = float(np.percentile(mse_va, 95))
    p99 = float(np.percentile(mse_va, 99))

    # Limiares por regime operacional (Letivo vs Não-Letivo)
    limiares_por_regime = {}
    for nome_reg, cond in [("Letivo", pf_val == "L"), ("Nao_Letivo", pf_val != "L")]:
        if int(cond.sum()) >= 50:
            limiares_por_regime[nome_reg] = {
                "P90": float(np.percentile(mse_va[cond], 90)),
                "P95": float(np.percentile(mse_va[cond], 95)),
                "P99": float(np.percentile(mse_va[cond], 99)),
                "n_janelas_val": int(cond.sum()),
            }

    # Taxa de alertas no conjunto de teste inédito
    taxa_alerta_teste_p95 = float(100.0 * np.mean(mse_te > p95)) if len(mse_te) > 0 else np.nan
    taxa_alerta_teste_p99 = float(100.0 * np.mean(mse_te > p99)) if len(mse_te) > 0 else np.nan

    # Auditoria nos eventos reais catalogados na EDA (Camada 2)
    df_ev_eda = pd.read_csv(caminho_eventos_eda) if os.path.exists(caminho_eventos_eda) else None
    ts_all = np.concatenate([ts_train, ts_val, ts_test])
    mse_all = np.concatenate([mse_tr, mse_va, mse_te])
    n_ev, p95_hits, p99_hits, rec_p95, rec_p99, snr_med = _avaliar_eventos_eda(
        df_ev_eda, predio, ts_all, mse_all, p95, p99
    )

    tempo_s = round(time.time() - t0, 1)

    # ---- PERSISTÊNCIA DOS 6 ARTEFATOS FECHADOS (ETAPA 10) ----
    nome_exp = f"{tipo_modelo}_T{T}_{versao}"
    pasta_exp = os.path.join(pasta_modelos, predio, nome_exp)
    os.makedirs(pasta_exp, exist_ok=True)
    os.makedirs(pasta_graficos, exist_ok=True)

    # 1) Pesos da Fase 2
    torch.save(modelo_f2.state_dict(), os.path.join(pasta_exp, "modelo_pesos.pt"))

    # 2) Scaler elétrico copiado para dentro da pasta do modelo
    if os.path.exists(caminho_scaler):
        shutil.copy2(caminho_scaler, os.path.join(pasta_exp, "scaler_eletrico.joblib"))

    # 3) Configurações e metadados
    config_meta = {
        "predio": predio,
        "experimento": nome_exp,
        "tipo_modelo": tipo_modelo,
        "T": int(T),
        "hidden_dim": int(hidden_dim),
        "latent_dim": int(latent_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "max_epocas": int(max_epocas),
        "patience": int(patience),
        "frac_filtro_fase1": float(frac_filtro_fase1),
        "seed": int(seed),
        "metadados_split": meta_split,
    }
    with open(os.path.join(pasta_exp, "config_e_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(config_meta, f, indent=2, ensure_ascii=False)

    # 4) Limiares calibrados + MSE médio por canal na validação
    erro_medio_canal = {
        col: float(val) for col, val in zip(cols_A, mse_va_canais.mean(axis=0))
    }
    limiares_dict = {
        "P90": p90,
        "P95": p95,
        "P99": p99,
        "corte_80pct_fase1_max_mse": corte_80_global,
        "limiares_por_regime": limiares_por_regime,
        "mse_medio_canal_val": erro_medio_canal,
    }
    with open(os.path.join(pasta_exp, "limiares.json"), "w", encoding="utf-8") as f:
        json.dump(limiares_dict, f, indent=2, ensure_ascii=False)

    # 5) Histórico época a época
    df_hist = pd.DataFrame(hist_f1 + hist_f2)
    df_hist.to_csv(os.path.join(pasta_exp, "historico_treino.csv"), index=False)

    # 6) Resumo de métricas
    resumo = {
        "Predio": predio,
        "Modelo": tipo_modelo,
        "T": int(T),
        "Epoca_F1": int(ep_f1),
        "Val_MSE_F1": round(val_mse_f1, 6),
        "Epoca_F2": int(ep_f2),
        "Val_MSE_F2": round(val_mse_f2, 6),
        "Melhoria_F2_%": round(100.0 * (val_mse_f1 - val_mse_f2) / max(1e-12, val_mse_f1), 2),
        "P95_Val": round(p95, 6),
        "P99_Val": round(p99, 6),
        "Alerta_Teste_P95_%": round(taxa_alerta_teste_p95, 2) if not np.isnan(taxa_alerta_teste_p95) else None,
        "Eventos_EDA_Aval": int(n_ev),
        "Recall_EDA_P95_%": round(rec_p95, 1) if not np.isnan(rec_p95) else None,
        "Recall_EDA_P99_%": round(rec_p99, 1) if not np.isnan(rec_p99) else None,
        "SNR_Mediana_P95": round(snr_med, 2) if not np.isnan(snr_med) else None,
        "Tempo_s": tempo_s,
        "Pasta_Modelo": pasta_exp,
    }
    with open(os.path.join(pasta_exp, "resumo_metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    # Salva curva de aprendizado Fase 1 vs Fase 2
    _plotar_curvas_aprendizado(
        df_hist,
        titulo=f"Curvas de Aprendizado (Fase 1 vs. Fase 2) — {predio} | {tipo_modelo.upper()} | T={T}",
        caminho_saida=os.path.join(pasta_graficos, f"curva_{predio}_{tipo_modelo}_T{T}.png"),
        dpi=dpi,
    )

    print(
        f"   ✅ Salvo em {pasta_exp} | Recall EDA (P95): {p95_hits}/{n_ev} "
        f"| SNR mediana: {resumo['SNR_Mediana_P95']}x | Tempo: {tempo_s}s"
    )

    del X_train, X_val, X_test, modelo_f2, mse_tr, mse_va, mse_te, mse_va_canais, mse_all
    gc.collect()

    return resumo


# ==============================================================================
# ORQUESTRADOR EM LOTE: ESTUDO DE ABLAÇÃO (ETAPA 6.2)
# ==============================================================================
def executar_estudo_ablacao_em_lote(
    predios=("CCET", "IEE"),
    tamanhos_T=(12, 24, 72),
    modelos=("lstm_ae", "standard_ae"),
    pasta_datasets="tabelas_auxiliares/datasets_prontos",
    pasta_modelos="modelos_treinados",
    pasta_graficos="graficos_modelagem/03_ablacao",
    pasta_auxiliar="tabelas_auxiliares",
    max_epocas=60,
    patience=8,
    batch_size=128,
    dpi=300,
):
    """
    Executa a ablação completa em lote (1 prédio e 1 T por vez na RAM) e gera
    o gráfico consolidado de decisão do tamanho de janela T e arquitetura.
    """
    os.makedirs(pasta_graficos, exist_ok=True)
    resultados = []

    print("=" * 72)
    print("ETAPA 6.2 — ESTUDO DE ABLAÇÃO EM LOTE (PYTORCH CPU / WSL2)")
    print("=" * 72)

    for predio in predios:
        for T in tamanhos_T:
            for tipo_modelo in modelos:
                res = treinar_modelo_duas_fases(
                    predio=predio,
                    T=T,
                    tipo_modelo=tipo_modelo,
                    pasta_datasets=pasta_datasets,
                    pasta_modelos=pasta_modelos,
                    pasta_graficos=pasta_graficos,
                    caminho_eventos_eda=os.path.join(pasta_auxiliar, "eventos_eda_referencia.csv"),
                    max_epocas=max_epocas,
                    patience=patience,
                    batch_size=batch_size,
                    versao="ablacao",
                    dpi=dpi,
                )
                resultados.append(res)

    df_res = pd.DataFrame(resultados)
    caminho_csv = os.path.join(pasta_auxiliar, "resultados_ablacao_pytorch.csv")
    df_res.to_csv(caminho_csv, index=False)

    # Gráfico consolidado da ablação (Val MSE Fase 2 + SNR dos Eventos da EDA)
    if not df_res.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

        piv_mse = df_res.pivot_table(index=["Predio", "T"], columns="Modelo", values="Val_MSE_F2")
        piv_mse.plot(kind="bar", ax=axes[0], color=["#1565c0", "#ef6c00"], width=0.72)
        axes[0].set_title("Erro de Reconstrução na Validação — Fase 2 (Menor é Melhor)", fontsize=11.5, fontweight="bold")
        axes[0].set_ylabel("Validation MSE (escala RobustScaler)", fontsize=10, fontweight="bold")
        axes[0].set_xlabel("(Prédio, Janela T)", fontsize=10, fontweight="bold")
        axes[0].grid(True, axis="y", linestyle="--", alpha=0.45)
        axes[0].tick_params(axis="x", rotation=25)

        piv_snr = df_res.pivot_table(index=["Predio", "T"], columns="Modelo", values="SNR_Mediana_P95")
        piv_snr.plot(kind="bar", ax=axes[1], color=["#2e7d32", "#8e24aa"], width=0.72)
        axes[1].axhline(1.0, color="#d62728", linestyle="--", linewidth=1.2, label="Limiar P95 (1.0x)")
        axes[1].set_title("Contraste dos Eventos Reais da EDA — Pico MSE / P95 (Maior é Melhor)", fontsize=11.5, fontweight="bold")
        axes[1].set_ylabel("Razão Sinal-Ruído (x acima do P95)", fontsize=10, fontweight="bold")
        axes[1].set_xlabel("(Prédio, Janela T)", fontsize=10, fontweight="bold")
        axes[1].grid(True, axis="y", linestyle="--", alpha=0.45)
        axes[1].tick_params(axis="x", rotation=25)

        fig.suptitle("Estudo de Ablação — LSTM-AE vs. Standard AE nos Tamanhos de Janela T", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        c_graf = os.path.join(pasta_graficos, "00_comparativo_ablacao_consolidado.png")
        fig.savefig(c_graf, bbox_inches="tight", dpi=dpi)
        fig.clf()
        plt.close(fig)
        gc.collect()
        print(f"\n📊 Gráfico consolidado da ablação salvo: {c_graf}")

    print(f"📄 Tabela completa salva em: {caminho_csv}")
    return df_res
