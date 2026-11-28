import os
import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

COLUNAS_LEITURA_BRUTA = [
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
    "network.rssi.value",
]

COLUNAS_SEIS_FASES = [
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
]

COLUNAS_ELETRICAS_5MIN = [
    "active_power.total",
    "active_power.phase.a",
    "active_power.phase.b",
    "active_power.phase.c",
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
]


def _converter_para_datetime(serie, fuso_local="America/Fortaleza"):
    """Converte Unix timestamp (s ou ms) ou string ISO para datetime local naive."""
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


def _extrair_eventos_infraestrutura(df, predio):
    """
    Camada 1: extrai eventos de apagão (delta_uptime < 0 ou lastgasp)
    e falhas de rede/comunicação (flag_inatividade == 1 sem queda de uptime ou RSSI < -85 dBm).
    """
    eventos = []
    df_ord = df.sort_values(
        [c for c in ["device.id", "device.timestamp"] if c in df.columns]
    ).copy()

    # 1. Eventos de lastgasp explícitos
    if "lastgasp" in df_ord.columns:
        df_lg = df_ord[df_ord["lastgasp"].notna()]
        for _, row in df_lg.iterrows():
            eventos.append({
                "predio": predio,
                "device_id": row.get("device.id", np.nan),
                "timestamp": row["device.timestamp"],
                "tipo_evento": "lastgasp",
                "detalhe": str(row["lastgasp"]),
                "uptime_s": row.get("device.uptime", np.nan),
                "rssi_dbm": row.get("network.rssi.value", np.nan),
                "gap_min": row.get("minutos_desde_ultima_leitura", np.nan),
            })

    # 2. Reinícios de dispositivo (delta_uptime < 0)
    if "device.uptime" in df_ord.columns:
        up = pd.to_numeric(df_ord["device.uptime"], errors="coerce")
        if "device.id" in df_ord.columns:
            diff_up = up.groupby(df_ord["device.id"]).diff()
        else:
            diff_up = up.diff()

        df_resets = df_ord[diff_up < 0]
        for _, row in df_resets.iterrows():
            eventos.append({
                "predio": predio,
                "device_id": row.get("device.id", np.nan),
                "timestamp": row["device.timestamp"],
                "tipo_evento": "reboot_uptime",
                "detalhe": "delta_uptime < 0 (queda de energia ou reinicio)",
                "uptime_s": row.get("device.uptime", np.nan),
                "rssi_dbm": row.get("network.rssi.value", np.nan),
                "gap_min": row.get("minutos_desde_ultima_leitura", np.nan),
            })

    # 3. Falhas de comunicação (flag_inatividade == 1 sem reinício de uptime)
    if "flag_inatividade" in df_ord.columns:
        df_in = df_ord[df_ord["flag_inatividade"] == 1].copy()
        if "device.uptime" in df_ord.columns:
            up = pd.to_numeric(df_ord["device.uptime"], errors="coerce")
            diff_up = (
                up.groupby(df_ord["device.id"]).diff()
                if "device.id" in df_ord.columns
                else up.diff()
            )
            df_in = df_in[diff_up.loc[df_in.index].fillna(0) >= 0]

        for _, row in df_in.iterrows():
            eventos.append({
                "predio": predio,
                "device_id": row.get("device.id", np.nan),
                "timestamp": row["device.timestamp"],
                "tipo_evento": "falha_comunicacao",
                "detalhe": "flag_inatividade == 1 com uptime continuo",
                "uptime_s": row.get("device.uptime", np.nan),
                "rssi_dbm": row.get("network.rssi.value", np.nan),
                "gap_min": row.get("minutos_desde_ultima_leitura", np.nan),
            })

    return pd.DataFrame(eventos)


def _interpolar_micro_lacunas(df, colunas, max_passos=1):
    """
    Interpola APENAS lacunas internas com tamanho <= max_passos (ex.: 1 passo = 5 min por jitter).
    Lacunas reais (>= 2 passos) permanecem estritamente como NaN.
    """
    df_out = df.copy()
    for col in colunas:
        if col not in df_out.columns:
            continue
        s = df_out[col]
        is_na = s.isna()
        if not is_na.any():
            continue

        primeira_valida = s.first_valid_index()
        ultima_valida = s.last_valid_index()
        if primeira_valida is None or ultima_valida is None:
            continue

        grupos = (is_na != is_na.shift()).cumsum()
        tamanhos = is_na.groupby(grupos).transform("sum")
        dentro = (s.index > primeira_valida) & (s.index < ultima_valida)
        mask_curta = is_na & (tamanhos <= max_passos) & dentro

        if mask_curta.any():
            s_interp = s.interpolate(method="linear")
            df_out.loc[mask_curta, col] = s_interp.loc[mask_curta]

    return df_out


def _detectar_congelamento(df_5min, predio, tol=1e-4, min_passos=4):
    """
    Detecta congelamento de sensor quando todas as 6 fases de tensão e corrente
    permanecem com variação < tol por pelo menos `min_passos` passos consecutivos (4 * 5min = 20 min),
    excluindo apagões reais (tensão ~ 0 V).
    """
    cols = [c for c in COLUNAS_SEIS_FASES if c in df_5min.columns]
    if len(cols) < 2:
        return pd.Series(0, index=df_5min.index, dtype="int8"), pd.DataFrame()

    sub = df_5min[cols]
    valido = sub.notna().all(axis=1)
    cols_v = [c for c in cols if "voltage" in c]
    nao_zerado = (sub[cols_v].abs().max(axis=1) > 1.0) if cols_v else True

    sem_variacao = (sub.diff().abs() < tol).all(axis=1) & valido & nao_zerado
    grupos = (sem_variacao != sem_variacao.shift()).cumsum()
    tamanhos = sem_variacao.groupby(grupos).transform("sum")

    mask_diff = sem_variacao & (tamanhos >= (min_passos - 1))
    mask_cong = mask_diff | (mask_diff.shift(-1, fill_value=False) & valido & nao_zerado)

    # Registra os intervalos congelados para auditoria
    intervalos = []
    if mask_cong.any():
        g_cong = (mask_cong != mask_cong.shift()).cumsum()
        for _, bloco in df_5min[mask_cong].groupby(g_cong[mask_cong]):
            intervalos.append({
                "predio": predio,
                "inicio": bloco.index.min(),
                "fim": bloco.index.max(),
                "passos_5min": len(bloco),
                "duracao_min": len(bloco) * 5,
            })

    return mask_cong.astype("int8"), pd.DataFrame(intervalos)


def adicionar_contexto_temporal_ufma(df_5min):
    """
    Adiciona codificação cíclica (hora e dia da semana) e o calendário oficial da UFMA (2025/2026):
      L = Letivo | F = Férias/Recesso | P = Feriado/Ponto Facultativo | S = Fim de Semana | O = Outros
    """
    idx = df_5min.index

    # Variáveis cíclicas (Grupo B)
    hora_decimal = idx.hour + idx.minute / 60.0
    df_5min["hora_sin"] = np.sin(2 * np.pi * hora_decimal / 24.0).astype("float32")
    df_5min["hora_cos"] = np.cos(2 * np.pi * hora_decimal / 24.0).astype("float32")
    df_5min["dia_semana_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7.0).astype("float32")
    df_5min["dia_semana_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7.0).astype("float32")

    # Calendário acadêmico UFMA 2025 e 2026
    feriados = pd.to_datetime([
        # 2025
        "2025-04-17", "2025-04-18", "2025-04-21", "2025-05-01",
        "2025-06-19", "2025-06-20", "2025-06-30", "2025-07-28",
        "2025-10-28", "2025-11-20", "2025-12-08", "2025-12-24",
        "2025-12-25", "2025-12-31",
        # 2026
        "2026-01-01", "2026-04-03", "2026-04-20", "2026-04-21",
        "2026-05-01", "2026-06-04", "2026-06-05", "2026-06-29",
        "2026-09-07", "2026-09-08", "2026-10-12", "2026-10-28",
        "2026-11-02", "2026-11-20", "2026-12-08",
    ]).date

    ferias_ranges = [
        ("2025-01-02", "2025-01-03"),
        ("2025-03-10", "2025-04-08"),
        ("2025-08-11", "2025-09-09"),
        ("2025-12-22", "2026-01-03"),
        ("2026-01-26", "2026-03-01"),
        ("2026-07-20", "2026-08-09"),
        ("2026-12-21", "2027-01-02"),
    ]

    letivo_ranges = [
        ("2025-04-09", "2025-08-09"),
        ("2025-09-15", "2026-01-23"),
        ("2026-03-16", "2026-07-18"),
        ("2026-08-17", "2026-12-19"),
    ]

    perfil = pd.Series("O", index=idx, dtype="object")

    for inicio, fim in letivo_ranges:
        mask = (idx >= pd.Timestamp(inicio)) & (
            idx <= pd.Timestamp(fim) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        )
        perfil.loc[mask] = "L"

    for inicio, fim in ferias_ranges:
        mask = (idx >= pd.Timestamp(inicio)) & (
            idx <= pd.Timestamp(fim) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        )
        perfil.loc[mask] = "F"

    perfil.loc[idx.dayofweek.isin([5, 6])] = "S"
    perfil.loc[np.isin(idx.date, feriados)] = "P"

    df_5min["perfil_dia"] = perfil
    return df_5min


def executar_camada1_em_lote(
    caminhos_dict,
    pasta_auxiliar="tabelas_auxiliares",
    max_passos_micro_lacuna=1,
    min_passos_congelamento=4,
    fuso_local="America/Fortaleza",
):
    """
    Processa os 7 medidores em lote (1 por vez na RAM):
      - Extrai eventos de infraestrutura (lastgasp, reboot_uptime, falha_comunicacao).
      - Gera e salva séries elétricas sincronizadas em 5 min (com flag_congelamento e calendário).
      - Preserva também `voltage_min_5min` para evitar diluição de zeramentos de 1 min (ex.: IEE).
    """
    pasta_series = os.path.join(pasta_auxiliar, "series_5min")
    os.makedirs(pasta_series, exist_ok=True)

    colunas_validas_set = set(COLUNAS_LEITURA_BRUTA)
    todos_eventos_infra = []
    todos_congelamentos = []
    resumo_predios = []
    caminhos_5min = {}

    print("=" * 70)
    print("ETAPA 2 — CAMADA 1 DETERMINÍSTICA E REAMOSTRAGEM EM 5 MINUTOS (LOTE)")
    print("=" * 70)

    for predio, caminho_csv in caminhos_dict.items():
        if not os.path.exists(caminho_csv):
            print(f"❌ [{predio}] Arquivo não encontrado: {caminho_csv}")
            continue

        print(f"\n🚀 Processando {predio}...")
        try:
            df = pd.read_csv(
                caminho_csv,
                usecols=lambda c: c in colunas_validas_set,
                low_memory=False,
            )

            if "device.timestamp" not in df.columns:
                raise ValueError("Coluna 'device.timestamp' não encontrada.")

            df["device.timestamp"] = _converter_para_datetime(
                df["device.timestamp"], fuso_local=fuso_local
            )
            df = df.dropna(subset=["device.timestamp"])

            # 1) Extração da Camada 1 ANTES de filtrar apenas pacotes elétricos
            df_infra = _extrair_eventos_infraestrutura(df, predio)
            if not df_infra.empty:
                todos_eventos_infra.append(df_infra)

            # 2) Filtra somente pacotes elétricos e calcula potência ativa total
            if "voltage.phase.a" not in df.columns:
                raise ValueError("Coluna 'voltage.phase.a' não encontrada.")

            df_elet = df[df["voltage.phase.a"].notna()].copy()
            del df
            gc.collect()

            cols_pot = ["active_power.phase.a", "active_power.phase.b", "active_power.phase.c"]
            if "active_power.total" not in df_elet.columns and all(
                c in df_elet.columns for c in cols_pot
            ):
                for c in cols_pot:
                    df_elet[c] = pd.to_numeric(df_elet[c], errors="coerce")
                df_elet["active_power.total"] = df_elet[cols_pot].sum(axis=1, min_count=1)

            # Ordena e remove timestamps duplicados (evita artefatos MQTT fora de ordem)
            df_elet = (
                df_elet.sort_values("device.timestamp")
                .drop_duplicates(subset=["device.timestamp"], keep="last")
                .set_index("device.timestamp")
            )

            cols_presentes = [c for c in COLUNAS_ELETRICAS_5MIN if c in df_elet.columns]
            for c in cols_presentes:
                df_elet[c] = pd.to_numeric(df_elet[c], errors="coerce").astype("float32")

            # 3) Reamostragem para grade regular de 5 minutos
            df_5min = df_elet[cols_presentes].resample("5min").mean().astype("float32")

            # Preserva tensão mínima dentro dos 5 min para não diluir zeramentos curtos (0 V)
            cols_v = [c for c in ["voltage.phase.a", "voltage.phase.b", "voltage.phase.c"] if c in df_elet.columns]
            if cols_v:
                df_5min["voltage_min_5min"] = (
                    df_elet[cols_v].min(axis=1).resample("5min").min().astype("float32")
                )

            del df_elet
            gc.collect()

            # 4) Detecção determinística de congelamento (antes de interpolar micro-lacunas)
            flag_cong, df_cong = _detectar_congelamento(
                df_5min, predio=predio, min_passos=min_passos_congelamento
            )
            if not df_cong.empty:
                todos_congelamentos.append(df_cong)

            # 5) Interpolação estrita de micro-lacunas (apenas 1 passo = 5 min por jitter de relógio)
            n_nans_antes = int(df_5min["voltage.phase.a"].isna().sum())
            cols_interp = cols_presentes + (
                ["voltage_min_5min"] if "voltage_min_5min" in df_5min.columns else []
            )
            df_5min = _interpolar_micro_lacunas(
                df_5min, colunas=cols_interp, max_passos=max_passos_micro_lacuna
            )
            n_nans_depois = int(df_5min["voltage.phase.a"].isna().sum())
            micro_curadas = n_nans_antes - n_nans_depois

            df_5min["flag_congelamento"] = flag_cong
            df_5min = adicionar_contexto_temporal_ufma(df_5min)

            # Salva série 5 min pronta em disco
            caminho_saida = os.path.join(pasta_series, f"{predio}_5min.csv")
            df_5min.to_csv(caminho_saida, index_label="timestamp")
            caminhos_5min[predio] = caminho_saida

            total_grade = len(df_5min)
            validos_eletricos = int(
                (df_5min["voltage.phase.a"].notna() & (df_5min["flag_congelamento"] == 0)).sum()
            )
            cobertura_pct = 100.0 * validos_eletricos / total_grade if total_grade > 0 else 0.0

            resumo_predios.append({
                "Predio": predio,
                "Inicio": df_5min.index.min(),
                "Fim": df_5min.index.max(),
                "Passos_Grade_5min": total_grade,
                "Passos_Validos_Limpos": validos_eletricos,
                "Cobertura_Valida_%": round(cobertura_pct, 2),
                "Micro_Lacunas_Curadas": micro_curadas,
                "Passos_Congelados": int(flag_cong.sum()),
                "Blocos_Congelamento": len(df_cong),
                "Eventos_Infra": len(df_infra),
            })

            print(
                f"  ✅ Salvo: {caminho_saida} | Cobertura válida: {cobertura_pct:.1f}% "
                f"| Micro-lacunas curadas: {micro_curadas} | Passos congelados: {int(flag_cong.sum())}"
            )

        except Exception as e:
            print(f"  ❌ Erro ao processar {predio}: {e}")
        finally:
            for var in ["df", "df_elet", "df_5min"]:
                if var in locals():
                    del locals()[var]
            gc.collect()

    # Salva catálogos consolidados da Camada 1
    df_infra_all = (
        pd.concat(todos_eventos_infra, ignore_index=True)
        if todos_eventos_infra
        else pd.DataFrame()
    )
    df_cong_all = (
        pd.concat(todos_congelamentos, ignore_index=True)
        if todos_congelamentos
        else pd.DataFrame()
    )
    df_resumo = pd.DataFrame(resumo_predios)

    df_infra_all.to_csv(os.path.join(pasta_auxiliar, "eventos_infraestrutura.csv"), index=False)
    df_cong_all.to_csv(os.path.join(pasta_auxiliar, "eventos_congelamento.csv"), index=False)
    df_resumo.to_csv(os.path.join(pasta_auxiliar, "resumo_camada1_5min.csv"), index=False)

    print("\n🎉 CAMADA 1 CONCLUÍDA! Tabelas salvas em:", pasta_auxiliar)
    return caminhos_5min, df_resumo