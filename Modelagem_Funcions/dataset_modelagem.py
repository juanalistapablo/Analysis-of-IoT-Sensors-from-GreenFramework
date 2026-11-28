import os
import gc
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# Grupo A: 7 canais elétricos locais (recebem RobustScaler e entram na função de perda MSE)
COLUNAS_GRUPO_A = [
    "active_power.total",
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
]

# Grupo B: 9 canais de contexto temporal/acadêmico (entram no Encoder, NÃO entram no MSE)
PERFIS_UFMA = ["L", "F", "P", "S", "O"]
COLUNAS_GRUPO_B = [
    "hora_sin",
    "hora_cos",
    "dia_semana_sin",
    "dia_semana_cos",
    "perfil_L",
    "perfil_F",
    "perfil_P",
    "perfil_S",
    "perfil_O",
]

# Catálogo consolidado dos eventos reais comprovados na EDA (Capítulo 5)
EVENTOS_EDA_PADRAO = [
    # CCET
    {"predio": "CCET", "data": "2025-07-07", "categoria": "congelamento", "camada": "Camada_1", "descricao": "Congelamento simultaneo das 6 fases (08h-16h)"},
    {"predio": "CCET", "data": "2025-11-09", "categoria": "domingo_atipico", "camada": "Camada_2", "descricao": "Elevacao atipica de carga (~150 A) em domingo"},
    {"predio": "CCET", "data": "2026-03-30", "categoria": "afundamento", "camada": "Camada_2", "descricao": "Afundamento critico de tensao + colapso abrupto de corrente"},
    {"predio": "CCET", "data": "2026-04-17", "categoria": "transiente_sistemico", "camada": "Camada_2", "descricao": "Transiente bidirecional sistemico de tensao (~15h)"},
    # PF
    {"predio": "PF", "data": "2025-11-09", "categoria": "domingo_atipico", "camada": "Camada_2", "descricao": "Consumo atipico dominical de campus"},
    {"predio": "PF", "data": "2025-11-16", "categoria": "domingo_desbalanceado", "camada": "Camada_2", "descricao": "Evento dominical com desbalanceamento extremo (>130 A)"},
    {"predio": "PF", "data": "2025-11-20", "categoria": "desperdicio_feriado", "camada": "Camada_2", "descricao": "Consumo elevado em feriado"},
    {"predio": "PF", "data": "2025-11-28", "categoria": "afundamento", "camada": "Camada_2", "descricao": "Afundamento severo trifasico + colapso de corrente (11h-13h)"},
    {"predio": "PF", "data": "2026-10-16", "categoria": "desperdicio_noturno", "camada": "Camada_2", "descricao": "Corrente elevada (~200 A) durante toda a madrugada"},
    # CCH
    {"predio": "CCH", "data": "2025-11-09", "categoria": "domingo_atipico", "camada": "Camada_2", "descricao": "Consumo atipico dominical de campus"},
    {"predio": "CCH", "data": "2025-11-10", "categoria": "carga_noturna", "camada": "Camada_2", "descricao": "Carga basal noturna elevada (60-110 A) e desbalanceada"},
    {"predio": "CCH", "data": "2026-04-07", "categoria": "congelamento", "camada": "Camada_1", "descricao": "Congelamento de leitura no medidor"},
    {"predio": "CCH", "data": "2026-10-20", "categoria": "afundamento", "camada": "Camada_2", "descricao": "Afundamento severo de tensao trifasica (10h-12h)"},
    # CCSO
    {"predio": "CCSO", "data": "2025-08-13", "categoria": "afundamento", "camada": "Camada_2", "descricao": "Afundamento subito de tensao (~110 V as 17h) em ferias"},
    {"predio": "CCSO", "data": "2025-11-09", "categoria": "domingo_atipico", "camada": "Camada_2", "descricao": "Evento dominical com pico vespertino/noturno (~200 A)"},
    {"predio": "CCSO", "data": "2025-11-24", "categoria": "congelamento", "camada": "Camada_1", "descricao": "Congelamento de telemetria"},
    # ODONTO
    {"predio": "ODONTO", "data": "2025-08-21", "categoria": "falha_aquisicao", "camada": "Camada_1", "descricao": "Falha de aquisicao de dados"},
    {"predio": "ODONTO", "data": "2025-11-24", "categoria": "afundamento", "camada": "Camada_2", "descricao": "Afundamento severo de tensao (~79 V) no expediente clinico"},
    {"predio": "ODONTO", "data": "2026-03-28", "categoria": "congelamento", "camada": "Camada_1", "descricao": "Congelamento trifasico das 6 curvas com degrau as 10h"},
    {"predio": "ODONTO", "data": "2026-04-17", "categoria": "transiente_sistemico", "camada": "Camada_2", "descricao": "Transiente bidirecional sistemico de tensao (~15h)"},
    {"predio": "ODONTO", "data": "2026-10-07", "categoria": "degraus_telemetria", "camada": "Camada_2", "descricao": "Degraus anomalos de telemetria"},
    # IEE
    {"predio": "IEE", "data": "2025-07-15", "categoria": "spike_negativo", "camada": "Camada_2", "descricao": "Spike negativo extremo de potencia ativa"},
    {"predio": "IEE", "data": "2025-08-28", "categoria": "zeramento_pico", "camada": "Camada_2", "descricao": "Duplo zeramento de tensao (0 V) + pico monofasico (~100 A)"},
    {"predio": "IEE", "data": "2026-10-14", "categoria": "desbalanceamento", "camada": "Camada_2", "descricao": "Forte desbalanceamento estrutural de corrente entre fases"},
    {"predio": "IEE", "data": "2026-10-19", "categoria": "zeramento_queda", "camada": "Camada_2", "descricao": "Zeramento instantaneo de tensao (14h) + queda retangular"},
    {"predio": "IEE", "data": "2026-10-20", "categoria": "queda_retangular", "camada": "Camada_2", "descricao": "Queda retangular abrupta de potencia"},
    # BIO
    {"predio": "BIO", "data": "2025-12-29", "categoria": "recesso_atipico", "camada": "Camada_2", "descricao": "Consumo diurno atipico no recesso natalino (80-100 A)"},
    {"predio": "BIO", "data": "2026-04-17", "categoria": "transiente_sistemico", "camada": "Camada_2", "descricao": "Transiente bidirecional sistemico de tensao (~15h) + queda corrente"},
    {"predio": "BIO", "data": "2026-10-02", "categoria": "distorcao_sinal", "camada": "Camada_2", "descricao": "Distorcao anomala do sinal eletrico"},
    {"predio": "BIO", "data": "2026-10-06", "categoria": "congelamento", "camada": "Camada_1", "descricao": "Travamento abrupto das 6 series trifasicas a partir das 03h"},
    {"predio": "BIO", "data": "2026-10-08", "categoria": "degraus_telemetria", "camada": "Camada_2", "descricao": "Degraus anomalos de telemetria"},
]


def salvar_catalogo_eventos_eda(pasta_auxiliar="tabelas_auxiliares"):
    """Salva o catálogo oficial de eventos conhecidos da EDA para validação (Event Recall)."""
    os.makedirs(pasta_auxiliar, exist_ok=True)
    df_ev = pd.DataFrame(EVENTOS_EDA_PADRAO)
    caminho = os.path.join(pasta_auxiliar, "eventos_eda_referencia.csv")
    df_ev.to_csv(caminho, index=False)
    print(f"📄 Catálogo de eventos da EDA salvo em: {caminho} ({len(df_ev)} eventos)")
    return df_ev


def _fatiar_janelas_continuas(matriz, timestamps_str, perfis_arr, mask_valido, T, stride=1):
    """
    Fatia janelas deslizantes contínuas (N, T, F) em float32 sem cruzar nenhum passo inválido.
    Retorna também o timestamp e o perfil do último passo (t_fim) de cada janela.
    """
    arr_ok = np.asarray(mask_valido, dtype=bool)
    n_features = matriz.shape[1]

    if not arr_ok.any():
        return (
            np.empty((0, T, n_features), dtype=np.float32),
            np.empty((0,), dtype="<U19"),
            np.empty((0,), dtype="<U1"),
        )

    padded = np.concatenate(([False], arr_ok, [False]))
    mudancas = np.diff(padded.astype(np.int8))
    inicios = np.where(mudancas == 1)[0]
    fins = np.where(mudancas == -1)[0]

    blocos_x = []
    blocos_ts = []
    blocos_pf = []

    for ini, fim in zip(inicios, fins):
        if (fim - ini) < T:
            continue
        sub_m = matriz[ini:fim]
        # sliding_window_view com axis=0 retorna (N, F, T) -> transpomos para (N, T, F)
        janelas = np.lib.stride_tricks.sliding_window_view(sub_m, window_shape=T, axis=0)
        janelas = janelas.transpose(0, 2, 1)[::stride]

        ts_fim = timestamps_str[ini + T - 1 : fim][::stride]
        pf_fim = perfis_arr[ini + T - 1 : fim][::stride]

        blocos_x.append(np.ascontiguousarray(janelas, dtype=np.float32))
        blocos_ts.append(ts_fim)
        blocos_pf.append(pf_fim)

    if not blocos_x:
        return (
            np.empty((0, T, n_features), dtype=np.float32),
            np.empty((0,), dtype="<U19"),
            np.empty((0,), dtype="<U1"),
        )

    X_out = np.concatenate(blocos_x, axis=0).astype(np.float32, copy=False)
    ts_out = np.concatenate(blocos_ts, axis=0)
    pf_out = np.concatenate(blocos_pf, axis=0)
    return X_out, ts_out, pf_out


def preparar_datasets_janelas_em_lote(
    caminhos_5min,
    tamanhos_T=(24,),
    predios_alvo=None,
    frac_dev=0.75,
    frac_treino_no_dev=0.75,
    stride_treino=1,
    stride_eval=1,
    pasta_saida="tabelas_auxiliares/datasets_prontos",
    pasta_auxiliar="tabelas_auxiliares",
):
    """
    Para cada prédio (1 por vez na RAM):
      1) Carrega a série de 5 min limpa da Camada 1.
      2) Cria o one-hot fixo dos 5 perfis do calendário UFMA (Grupo B).
      3) Divide cronologicamente: Treino (75% de 75%) | Validacao (25% de 75%) | Teste (25% finais).
      4) Ajusta RobustScaler EXCLUSIVAMENTE no Treino (Grupo A) e transforma os demais blocos.
      5) Gera e salva janelas float32 comprimidas (.npz), scaler (.joblib) e metadados (.json)
         para cada T solicitado, além de auditar onde caíram os eventos conhecidos da EDA.
    """
    os.makedirs(pasta_saida, exist_ok=True)
    df_eventos_eda = salvar_catalogo_eventos_eda(pasta_auxiliar=pasta_auxiliar)

    if predios_alvo is None:
        predios_processar = list(caminhos_5min.keys())
    else:
        predios_processar = [p for p in predios_alvo if p in caminhos_5min]

    resumo_datasets = []
    auditoria_eventos = []

    print("\n" + "=" * 72)
    print(f"ETAPAS 3 & 4 — PREPARAÇÃO DE DATASETS (RobustScaler + Janelas T={list(tamanhos_T)})")
    print("=" * 72)

    for predio in predios_processar:
        caminho_csv = caminhos_5min[predio]
        if not os.path.exists(caminho_csv):
            print(f"❌ [{predio}] Arquivo 5 min não encontrado: {caminho_csv}")
            continue

        print(f"\n🚀 Processando {predio}...")
        try:
            df = pd.read_csv(caminho_csv, low_memory=False)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("timestamp").reset_index(drop=True)

            # Confere presença de todos os 7 canais do Grupo A
            faltando_a = [c for c in COLUNAS_GRUPO_A if c not in df.columns]
            if faltando_a:
                raise ValueError(f"Colunas do Grupo A ausentes em {predio}: {faltando_a}")

            # Monta one-hot fixo dos 5 perfis do calendário (Grupo B)
            if "perfil_dia" not in df.columns:
                df["perfil_dia"] = "O"
            for p in PERFIS_UFMA:
                df[f"perfil_{p}"] = (df["perfil_dia"] == p).astype("float32")

            # Máscara de linhas válidas (sem NaN elétrico e sem congelamento de sensor)
            valido = df[COLUNAS_GRUPO_A].notna().all(axis=1)
            if "flag_congelamento" in df.columns:
                valido &= df["flag_congelamento"] == 0

            idx_val = np.where(valido.values)[0]
            if len(idx_val) < 100:
                print(f"  ⚠️ [{predio}] Poucos pontos válidos ({len(idx_val)}). Pulando.")
                continue

            # Fronteiras cronológicas exatas sem vazamento
            n_val = len(idx_val)
            pos_treino_fim = idx_val[min(n_val - 1, int(n_val * frac_dev * frac_treino_no_dev))]
            pos_dev_fim = idx_val[min(n_val - 1, int(n_val * frac_dev))]

            data_ini = df["timestamp"].iloc[idx_val[0]]
            data_treino_fim = df["timestamp"].iloc[pos_treino_fim]
            data_dev_fim = df["timestamp"].iloc[pos_dev_fim]
            data_fim = df["timestamp"].iloc[idx_val[-1]]

            # Ajuste do RobustScaler EXCLUSIVAMENTE nas linhas válidas do Treino
            mask_treino_fit = np.zeros(len(df), dtype=bool)
            mask_treino_fit[:pos_treino_fim] = valido.values[:pos_treino_fim]

            scaler = RobustScaler()
            X_a_bruto = df[COLUNAS_GRUPO_A].values.astype(np.float32)
            scaler.fit(X_a_bruto[mask_treino_fit])

            # Transforma apenas linhas válidas (inválidas ficam NaN para segurança extra)
            X_a_norm = np.full_like(X_a_bruto, np.nan, dtype=np.float32)
            X_a_norm[valido.values] = scaler.transform(X_a_bruto[valido.values]).astype(np.float32)

            X_b = df[COLUNAS_GRUPO_B].values.astype(np.float32)
            matriz_completa = np.concatenate([X_a_norm, X_b], axis=1).astype(np.float32)

            ts_str = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").values.astype("<U19")
            perfis_arr = df["perfil_dia"].fillna("O").astype(str).values.astype("<U1")

            del X_a_bruto, X_a_norm, X_b
            gc.collect()

            # Fatiamento independente por split para cada T candidato
            for T in tamanhos_T:
                pasta_t_predio = os.path.join(pasta_saida, f"T{T}", predio)
                os.makedirs(pasta_t_predio, exist_ok=True)

                X_tr, ts_tr, pf_tr = _fatiar_janelas_continuas(
                    matriz_completa[:pos_treino_fim],
                    ts_str[:pos_treino_fim],
                    perfis_arr[:pos_treino_fim],
                    valido.values[:pos_treino_fim],
                    T=T,
                    stride=stride_treino,
                )
                X_va, ts_va, pf_va = _fatiar_janelas_continuas(
                    matriz_completa[pos_treino_fim:pos_dev_fim],
                    ts_str[pos_treino_fim:pos_dev_fim],
                    perfis_arr[pos_treino_fim:pos_dev_fim],
                    valido.values[pos_treino_fim:pos_dev_fim],
                    T=T,
                    stride=stride_eval,
                )
                X_te, ts_te, pf_te = _fatiar_janelas_continuas(
                    matriz_completa[pos_dev_fim:],
                    ts_str[pos_dev_fim:],
                    perfis_arr[pos_dev_fim:],
                    valido.values[pos_dev_fim:],
                    T=T,
                    stride=stride_eval,
                )

                # Salva tensores compactados (float32), scaler e metadados reprodutíveis
                caminho_npz = os.path.join(pasta_t_predio, "dados_janelas.npz")
                np.savez_compressed(
                    caminho_npz,
                    X_train=X_tr,
                    ts_train=ts_tr,
                    perfis_train=pf_tr,
                    X_val=X_va,
                    ts_val=ts_va,
                    perfis_val=pf_va,
                    X_test=X_te,
                    ts_test=ts_te,
                    perfis_test=pf_te,
                )

                joblib.dump(scaler, os.path.join(pasta_t_predio, "scaler_eletrico.joblib"))

                metadados = {
                    "predio": predio,
                    "T": int(T),
                    "duracao_horas": round(T * 5 / 60.0, 2),
                    "stride_treino": int(stride_treino),
                    "stride_eval": int(stride_eval),
                    "normalizador": "RobustScaler (fit apenas no Treino)",
                    "colunas_grupo_A": COLUNAS_GRUPO_A,
                    "colunas_grupo_B": COLUNAS_GRUPO_B,
                    "n_canais_A": len(COLUNAS_GRUPO_A),
                    "n_canais_B": len(COLUNAS_GRUPO_B),
                    "n_canais_total": len(COLUNAS_GRUPO_A) + len(COLUNAS_GRUPO_B),
                    "datas_split": {
                        "inicio_serie": str(data_ini),
                        "fim_treino": str(data_treino_fim),
                        "fim_validacao": str(data_dev_fim),
                        "fim_teste": str(data_fim),
                    },
                    "shapes": {
                        "X_train": list(X_tr.shape),
                        "X_val": list(X_va.shape),
                        "X_test": list(X_te.shape),
                    },
                }
                with open(os.path.join(pasta_t_predio, "metadados_split.json"), "w", encoding="utf-8") as f:
                    json.dump(metadados, f, indent=2, ensure_ascii=False)

                tam_mb = os.path.getsize(caminho_npz) / (1024 * 1024)
                resumo_datasets.append({
                    "Predio": predio,
                    "T": T,
                    "Janelas_Treino": len(X_tr),
                    "Janelas_Val": len(X_va),
                    "Janelas_Teste": len(X_te),
                    "Inicio_Treino": data_ini.strftime("%Y-%m-%d"),
                    "Corte_Val": data_treino_fim.strftime("%Y-%m-%d"),
                    "Corte_Teste": data_dev_fim.strftime("%Y-%m-%d"),
                    "Fim_Teste": data_fim.strftime("%Y-%m-%d"),
                    "Arquivo_MB": round(tam_mb, 2),
                })

                print(
                    f"  ✅ T={T:3d} | Treino: {len(X_tr):6d} | Val: {len(X_va):5d} | "
                    f"Teste: {len(X_te):5d} | Disco: {tam_mb:.1f} MB"
                )

                # Audita em qual bloco caiu cada evento conhecido da EDA (apenas para o 1º T da lista)
                if T == tamanhos_T[0]:
                    ev_pred = df_eventos_eda[df_eventos_eda["predio"] == predio]
                    dias_tr = set(t[:10] for t in ts_tr)
                    dias_va = set(t[:10] for t in ts_va)
                    dias_te = set(t[:10] for t in ts_te)

                    for _, ev in ev_pred.iterrows():
                        d = ev["data"]
                        n_tr = int(sum(1 for t in ts_tr if t.startswith(d))) if d in dias_tr else 0
                        n_va = int(sum(1 for t in ts_va if t.startswith(d))) if d in dias_va else 0
                        n_te = int(sum(1 for t in ts_te if t.startswith(d))) if d in dias_te else 0

                        if n_te > 0:
                            bloco_ev = "Teste (Inedito)"
                        elif n_va > 0:
                            bloco_ev = "Validacao"
                        elif n_tr > 0:
                            bloco_ev = "Treino (Filtro Fase 1)"
                        else:
                            bloco_ev = "Sem Janela (Congelado/Lacuna)"

                        auditoria_eventos.append({
                            "Predio": predio,
                            "Data": d,
                            "Categoria": ev["categoria"],
                            "Camada": ev["camada"],
                            "Bloco_Split": bloco_ev,
                            "Janelas_no_Dia": n_tr + n_va + n_te,
                        })

                del X_tr, ts_tr, pf_tr, X_va, ts_va, pf_va, X_te, ts_te, pf_te
                gc.collect()

        except Exception as e:
            print(f"  ❌ Erro ao preparar {predio}: {e}")
        finally:
            for var in ["df", "matriz_completa", "ts_str", "perfis_arr"]:
                if var in locals():
                    del locals()[var]
            gc.collect()

    df_resumo = pd.DataFrame(resumo_datasets)
    df_aud_ev = pd.DataFrame(auditoria_eventos)

    df_resumo.to_csv(os.path.join(pasta_auxiliar, "resumo_datasets_janelas.csv"), index=False)
    df_aud_ev.to_csv(os.path.join(pasta_auxiliar, "auditoria_eventos_nos_splits.csv"), index=False)

    print("\n🎉 DATASETS PRONTOS E AUDITORIA DE EVENTOS SALVA EM:", pasta_saida)
    return df_resumo, df_aud_ev