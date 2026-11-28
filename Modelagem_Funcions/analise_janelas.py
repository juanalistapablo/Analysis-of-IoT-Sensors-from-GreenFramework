import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COLUNAS_GRUPO_A = [
    "active_power.total",
    "voltage.phase.a",
    "voltage.phase.b",
    "voltage.phase.c",
    "current.phase.a",
    "current.phase.b",
    "current.phase.c",
]


def _contar_janelas_em_segmentos(mask_valido, T, stride=1):
    """
    Conta quantas janelas contínuas de tamanho T (com passo `stride`) sobrevivem
    sem cruzar nenhum passo inválido (NaN ou congelamento), além da % de pontos retidos.
    """
    arr = np.asarray(mask_valido, dtype=bool)
    total_validos = int(arr.sum())
    if total_validos == 0:
        return 0, 0, 0.0

    # Encontra início e fim de cada bloco contíguo de True
    padded = np.concatenate(([False], arr, [False]))
    mudancas = np.diff(padded.astype(np.int8))
    inicios = np.where(mudancas == 1)[0]
    fins = np.where(mudancas == -1)[0]
    comprimentos = fins - inicios

    blocos_uteis = comprimentos[comprimentos >= T]
    if len(blocos_uteis) == 0:
        return 0, 0, 0.0

    n_janelas = int(np.sum(((blocos_uteis - T) // stride) + 1))
    pontos_retidos = int(np.sum(blocos_uteis))
    retencao_pct = 100.0 * pontos_retidos / total_validos
    return n_janelas, pontos_retidos, retencao_pct


def executar_auditoria_janelas_e_perfis(
    caminhos_5min,
    tamanhos_T=(12, 24, 36, 72, 288),
    stride=1,
    frac_dev=0.75,
    pasta_graficos="graficos_modelagem/02_janelas",
    pasta_auxiliar="tabelas_auxiliares",
    dpi=300,
):
    """
    Processa os 7 prédios em lote (1 por vez) para:
      1) Calcular sobrevivência de janelas (total, dev 75% e teste 25%) para cada T candidato.
      2) Auditar quantos dias válidos de cada perfil do calendário (L, F, P, S, O) caem no dev vs teste.
      3) Gerar 3 gráficos de decisão em 300 DPI.
    """
    os.makedirs(pasta_graficos, exist_ok=True)
    os.makedirs(pasta_auxiliar, exist_ok=True)

    print("\n" + "=" * 70)
    print("ETAPAS 4 & 6.1 — AUDITORIA DE SOBREVIVÊNCIA DE JANELAS E PERFIS (LOTE)")
    print("=" * 70)

    registros_janelas = []
    registros_perfis = []
    cols_necessarias = set(COLUNAS_GRUPO_A + ["timestamp", "flag_congelamento", "perfil_dia"])

    for predio, caminho in caminhos_5min.items():
        if not os.path.exists(caminho):
            continue

        print(f"🔎 Auditando janelas e perfis: {predio}")
        df = pd.read_csv(
            caminho,
            usecols=lambda c: c in cols_necessarias,
            low_memory=False,
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        cols_a = [c for c in COLUNAS_GRUPO_A if c in df.columns]
        valido = df[cols_a].notna().all(axis=1)
        if "flag_congelamento" in df.columns:
            valido &= df["flag_congelamento"] == 0

        # Encontra índice temporal do corte cronológico de 75% sobre os pontos válidos
        idx_validos = np.where(valido.values)[0]
        if len(idx_validos) < 50:
            del df
            gc.collect()
            continue

        pos_corte = idx_validos[int(len(idx_validos) * frac_dev)]
        data_corte = df["timestamp"].iloc[pos_corte]

        mask_dev = valido.values[:pos_corte]
        mask_teste = valido.values[pos_corte:]

        # 1) Sobrevivência para cada T
        for T in tamanhos_T:
            n_tot, _, ret_tot = _contar_janelas_em_segmentos(valido.values, T, stride=stride)
            n_dev, _, ret_dev = _contar_janelas_em_segmentos(mask_dev, T, stride=stride)
            n_tst, _, ret_tst = _contar_janelas_em_segmentos(mask_teste, T, stride=stride)

            registros_janelas.append({
                "Predio": predio,
                "T_passos": T,
                "Duracao_Horas": round(T * 5 / 60.0, 2),
                "Janelas_Total": n_tot,
                "Retencao_Total_%": round(ret_tot, 2),
                "Janelas_Dev_75%": n_dev,
                "Retencao_Dev_%": round(ret_dev, 2),
                "Janelas_Teste_25%": n_tst,
                "Retencao_Teste_%": round(ret_tst, 2),
                "Data_Corte_75_25": data_corte.strftime("%Y-%m-%d %H:%M"),
            })

        # 2) Cobertura de perfis do calendário em dias equivalentes (288 passos = 1 dia)
        if "perfil_dia" in df.columns:
            df_val = df.loc[valido, ["timestamp", "perfil_dia"]].copy()
            df_val["bloco"] = np.where(df_val["timestamp"] < data_corte, "Dev_75%", "Teste_25%")
            contagem = df_val.groupby(["bloco", "perfil_dia"]).size().unstack(fill_value=0)
            for bloco_nome in ["Dev_75%", "Teste_25%"]:
                linha = {"Predio": predio, "Bloco": bloco_nome}
                for p in ["L", "F", "P", "S", "O"]:
                    passos = int(contagem.loc[bloco_nome, p]) if (bloco_nome in contagem.index and p in contagem.columns) else 0
                    linha[f"Dias_{p}"] = round(passos / 288.0, 1)
                registros_perfis.append(linha)

        del df
        gc.collect()

    df_janelas = pd.DataFrame(registros_janelas)
    df_perfis = pd.DataFrame(registros_perfis)

    df_janelas.to_csv(
        os.path.join(pasta_auxiliar, "auditoria_sobrevivencia_janelas.csv"), index=False
    )
    df_perfis.to_csv(
        os.path.join(pasta_auxiliar, "auditoria_perfis_treino_teste.csv"), index=False
    )

    if df_janelas.empty:
        return df_janelas, df_perfis

    # --- GRÁFICO 1: Quantidade absoluta de janelas válidas por T e por prédio ---
    piv_abs = df_janelas.pivot(index="Predio", columns="T_passos", values="Janelas_Total")
    rotulos_T = [f"T={t} ({t*5/60:g}h)" for t in piv_abs.columns]

    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    piv_abs.plot(kind="bar", ax=ax, width=0.8, colormap="viridis")
    ax.set_title(
        "Sobrevivência de Janelas Deslizantes Contínuas por Tamanho de Janela (T)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Prédio / Medidor", fontsize=11, fontweight="bold")
    ax.set_ylabel("Número de Janelas Contínuas Válidas (stride = 1)", fontsize=11, fontweight="bold")
    ax.legend(rotulos_T, title="Tamanho da Janela", frameon=True, fontsize=9.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    plt.xticks(rotation=0, fontsize=10.5)
    plt.tight_layout()
    c1 = os.path.join(pasta_graficos, "01_sobrevivencia_janelas_absoluto.png")
    fig.savefig(c1, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    print(f"  ✅ Gráfico salvo: {c1}")

    # --- GRÁFICO 2: Retenção percentual de dados válidos vs. T ---
    piv_ret = df_janelas.pivot(index="T_passos", columns="Predio", values="Retencao_Total_%")
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x_pos = np.arange(len(piv_ret.index))
    for predio in piv_ret.columns:
        ax.plot(
            x_pos,
            piv_ret[predio].values,
            marker="o",
            linewidth=2.0,
            markersize=6.5,
            label=predio,
        )
    ax.axhline(90, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.7, label="Referência 90% de retenção")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"T={t}\n({t*5/60:g}h)" for t in piv_ret.index], fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title(
        "Percentual de Dados Elétricos Válidos Retidos por Tamanho de Janela (T)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Tamanho da Janela (Passos de 5 min)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Retenção de Dados Válidos (%)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=10)
    plt.tight_layout()
    c2 = os.path.join(pasta_graficos, "02_retencao_percentual_janelas.png")
    fig.savefig(c2, bbox_inches="tight", dpi=dpi)
    fig.clf()
    plt.close(fig)
    print(f"  ✅ Gráfico salvo: {c2}")

    # --- GRÁFICO 3: Cobertura de Perfis do Calendário (Dev 75% vs Teste 25%) ---
    if not df_perfis.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), sharey=True)
        cores_perfis = {
            "Dias_L": ("#212121", "Letivo (L)"),
            "Dias_F": ("#2e7d32", "Férias/Recesso (F)"),
            "Dias_P": ("#d62728", "Feriado/Facultativo (P)"),
            "Dias_S": ("#4fc3f7", "Fim de Semana (S)"),
            "Dias_O": ("#9e9e9e", "Outros (O)"),
        }
        for ax, bloco, titulo_b in zip(
            axes,
            ["Dev_75%", "Teste_25%"],
            ["Desenvolvimento — Primeiros 75%", "Teste Cronológico — 25% Finais"],
        ):
            sub = df_perfis[df_perfis["Bloco"] == bloco].set_index("Predio")
            bottom = np.zeros(len(sub))
            for col_p, (cor, lbl) in cores_perfis.items():
                vals = sub[col_p].values
                ax.bar(sub.index, vals, bottom=bottom, color=cor, label=lbl, width=0.65)
                bottom += vals
            ax.set_title(titulo_b, fontsize=12, fontweight="bold", pad=8)
            ax.set_xlabel("Prédio / Medidor", fontsize=10.5, fontweight="bold")
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)
            ax.tick_params(axis="x", labelsize=10)

        axes[0].set_ylabel("Dias Equivalentes Válidos (288 passos/dia)", fontsize=10.5, fontweight="bold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False, fontsize=10)
        fig.suptitle(
            "Auditoria de Cobertura dos Perfis do Calendário UFMA (Divisão 75% / 25%)",
            fontsize=14,
            fontweight="bold",
            y=1.09,
        )
        plt.tight_layout()
        c3 = os.path.join(pasta_graficos, "03_cobertura_perfis_treino_teste.png")
        fig.savefig(c3, bbox_inches="tight", dpi=dpi)
        fig.clf()
        plt.close(fig)
        print(f"  ✅ Gráfico salvo: {c3}")

    gc.collect()
    print("\n🎉 AUDITORIA DE JANELAS E PERFIS FINALIZADA!")
    return df_janelas, df_perfis