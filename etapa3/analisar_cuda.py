#!/usr/bin/env python3
"""
Analises da Etapa 3 (CUDA) - DEC107.

Uso: python analisar_cuda.py [saida/resultados_cuda.csv] [saida/resultados_mpi.csv] [saida/resultados_finais.csv]
     (MPI e OpenMP sao opcionais, para a comparacao entre abordagens)

Gera em graficos_cuda/:
  A_bloco_tempo_speedup.png       tempo e speedup por configuracao (regiao padrao)
  B_kernels_desbalanceamento.png  tempo, FBC e eficiencia SIMT (cavalos-marinhos)
  B_decomposicao_tempo.png        H2D x kernel x D2H
  C_escala_problema.png           tempo, Gpix/s e % de D2H vs resolucao
  D_efeito_chunk.png              efeito do chunk (persist)
  E_streams.png                   sobreposicao calculo x transferencia
  F_bonus.png                     simetria e atalho (fora do ranking oficial)
  G_escalabilidade_blocos.png/.csv  escalabilidade forte e fraca (+ Karp-Flatt)
  comparacao_abordagens.png/.csv  serial x OpenMP x MPI x CUDA (speedup sobre o serial do proprio hardware)
  tabela_resumo_cuda.csv
"""
import os
import re
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy import stats as _stats
    def _t(n): return _stats.t.ppf(0.975, df=max(n - 1, 1))
except ImportError:
    def _t(n): return 1.96

CSV_CUDA = sys.argv[1] if len(sys.argv) > 1 else "saida/resultados_cuda.csv"
CSV_MPI = sys.argv[2] if len(sys.argv) > 2 else "saida/resultados_mpi.csv"
CSV_OMP = sys.argv[3] if len(sys.argv) > 3 else "saida/resultados_finais.csv"
OUT = Path("graficos_cuda"); OUT.mkdir(exist_ok=True)

NUM = ["BlocoX", "BlocoY", "Chunk", "Streams", "PBlocks", "T_Med_Glob", "T_Med_Seq", "T_H2D", "T_Kernel", "T_D2H",
       "T_Alloc", "T_Escrita", "FBC_Bloco", "FBC_SM", "Efic_SIMT", "Gpix_s", "repeticao"]
TXT = ("Modo", "Kernel", "caso", "baseline_key", "Resolucao", "Simetria", "Atalho")


def rotulo(r):
    s = f'{r["Kernel"]} {r["bloco"]}'
    if r["Kernel"] == "Persist":
        s += f' C={int(r["Chunk"])}'
    if r["Streams"] > 1:
        s += f' S={int(r["Streams"])}'
    return s


def carregar():
    if not os.path.exists(CSV_CUDA):
        sys.exit(f"Arquivo '{CSV_CUDA}' nao encontrado.")
    df = pd.read_csv(CSV_CUDA)
    df.columns = [c.strip() for c in df.columns]
    for c in NUM:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in TXT:
        df[c] = df[c].astype(str).str.strip()
    df["bloco"] = df["BlocoX"].fillna(0).astype(int).astype(str) + "x" + df["BlocoY"].fillna(0).astype(int).astype(str)
    df["config"] = df.apply(rotulo, axis=1)
    return df


def baselines(df):
    out = []
    for key, g in df[df["Modo"] == "Sequencial"].groupby("baseline_key"):
        n = len(g); m = g["T_Med_Glob"].mean()
        sd = g["T_Med_Glob"].std(ddof=1) if n > 1 else 0.0
        out.append(dict(baseline_key=key, seq_media=m, seq_desvio=sd, seq_n=n,
                        seq_ic95=_t(n) * sd / (n ** 0.5) if n > 1 else 0.0))
    return pd.DataFrame(out)


def tabela(df, base, caso):
    t = df[(df["Modo"] == "CUDA") & (df["caso"] == caso)].copy()
    if t.empty:
        return t
    t = t.merge(base, on="baseline_key", how="left")
    t["speedup"] = t["seq_media"] / t["T_Med_Glob"]
    t["sp_min"] = (t["seq_media"] - t["seq_ic95"]) / t["T_Med_Glob"]
    t["sp_max"] = (t["seq_media"] + t["seq_ic95"]) / t["T_Med_Glob"]
    t["pct_d2h"] = 100 * t["T_D2H"] / t["T_Med_Glob"]
    return t


def salvar(fig, nome):
    fig.tight_layout(); fig.savefig(OUT / nome, dpi=300); plt.close(fig); print("Gerado:", nome)


def barras(ax, x, g, col, ylabel, titulo):
    ax.bar(x, g[col]); ax.set_xticks(x); ax.set_xticklabels(g["config"], rotation=40, ha="right", fontsize=8)
    ax.set(ylabel=ylabel, title=titulo); ax.grid(alpha=.3, axis="y")


def graf_A(t):
    if t.empty: return
    g = t.sort_values(["Kernel", "BlocoX", "BlocoY"])
    x = list(range(len(g)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    barras(a1, x, g, "T_Med_Glob", "Tempo medio total (s)", "Regiao padrao - tempo")
    yerr = [g["speedup"] - g["sp_min"], g["sp_max"] - g["speedup"]]
    a2.bar(x, g["speedup"], yerr=yerr, capsize=3); a2.set_xticks(x)
    a2.set_xticklabels(g["config"], rotation=40, ha="right", fontsize=8)
    a2.set(ylabel="Speedup vs. serial (CPU)", title="Regiao padrao - speedup"); a2.grid(alpha=.3, axis="y")
    salvar(fig, "A_bloco_tempo_speedup.png")


def graf_B(t):
    if t.empty: return
    g = t.sort_values(["Kernel", "BlocoX", "BlocoY", "Chunk"])
    x = list(range(len(g)))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, col, yl, tt in zip(axs, ["T_Med_Glob", "FBC_SM", "Efic_SIMT"],
                               ["Tempo medio total (s)", "(Wmax - Wmin) / Wmax", "sum(uteis) / sum(32 x max)"],
                               ["Tempo", "FBC por SM (iteracoes executadas)", "Eficiencia SIMT (1 = sem divergencia)"]):
        barras(ax, x, g, col, yl, f"Cavalos-marinhos - {tt}")
    salvar(fig, "B_kernels_desbalanceamento.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x, g["T_H2D"], label="H2D")
    ax.bar(x, g["T_Kernel"], bottom=g["T_H2D"], label="Kernel")
    ax.bar(x, g["T_D2H"], bottom=g["T_H2D"] + g["T_Kernel"], label="D2H")
    ax.set_xticks(x); ax.set_xticklabels(g["config"], rotation=40, ha="right", fontsize=8)
    ax.set(ylabel="Tempo medio (s)", title="Cavalos-marinhos - decomposicao do tempo"); ax.legend(); ax.grid(alpha=.3, axis="y")
    salvar(fig, "B_decomposicao_tempo.png")


def graf_C(df, base):
    t = tabela(df, base, "C_escala")
    if t.empty: return
    t["res_n"] = t["Resolucao"].str.split("x").str[0].astype(int)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, g in t.groupby("Kernel"):
        g = g.sort_values("res_n")
        axs[0].plot(g["res_n"], g["T_Med_Glob"], "o-", label=k)
        axs[1].plot(g["res_n"], g["Gpix_s"], "o-", label=k)
        axs[2].plot(g["res_n"], g["pct_d2h"], "o-", label=k)
    axs[0].set(xlabel="Resolucao (N x N)", ylabel="Tempo (s)", title="Tempo vs. tamanho do problema", xscale="log", yscale="log")
    axs[1].set(xlabel="Resolucao (N x N)", ylabel="Gpixel/s", title="Vazao (ideal = constante)", xscale="log")
    axs[2].set(xlabel="Resolucao (N x N)", ylabel="% do tempo total", title="Parcela da copia D2H", xscale="log")
    for a in axs: a.legend(); a.grid(alpha=.3)
    salvar(fig, "C_escala_problema.png")


def graf_D(df):
    d = df[(df["Modo"] == "CUDA") & (df["caso"] == "D_chunk")].sort_values("Chunk")
    if d.empty: return
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, col, yl in zip(axs, ["T_Med_Glob", "FBC_SM", "Efic_SIMT"], ["Tempo medio (s)", "FBC por SM", "Eficiencia SIMT"]):
        ax.plot(d["Chunk"], d[col], "o-"); ax.set_xscale("log")
        ax.set(xlabel="Chunk (pixels por lane)", ylabel=yl, title=f"Efeito do chunk - {yl}"); ax.grid(alpha=.3)
    salvar(fig, "D_efeito_chunk.png")


def graf_E(df, base):
    t = tabela(df, base, "E_streams")
    if t.empty: return
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for res, g in t.groupby("Resolucao"):
        g = g.sort_values("Streams")
        ax.plot(g["Streams"], g["T_Med_Glob"], "o-", label=res)
    ax.set(xlabel="Streams (faixas)", ylabel="Tempo medio total (s)", title="Sobreposicao calculo x transferencia D2H")
    ax.legend(); ax.grid(alpha=.3)
    salvar(fig, "E_streams.png")


def graf_F(df, base, ta):
    """Bonus: otimizacoes que reduzem o trabalho (nao entram no ranking oficial)."""
    partes = [tabela(df, base, c) for c in ("F_simetria", "F_atalho", "F_sim_atalho")]
    partes = [p for p in partes if not p.empty]
    if not partes: return
    ref = ta[(ta["bloco"] == "16x16") & (ta["Streams"] <= 1)] if not ta.empty else ta
    t = pd.concat([ref] + partes, ignore_index=True)
    t["rot"] = t["Kernel"] + t.apply(lambda r: (" +sim" if r["Simetria"] == "Aplicada" else "")
                                     + (" +atalho" if r["Atalho"] == "Sim" else ""), axis=1)
    t = t.sort_values(["Kernel", "rot"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(t["rot"], t["speedup"]); ax.set_ylabel("Speedup vs. serial (CPU)")
    ax.set_title("Bonus - simetria e atalho (regiao padrao 4096x4096)"); ax.grid(alpha=.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    salvar(fig, "F_bonus.png")


def graf_G(df):
    """Escalabilidade pelo n. de blocos do kernel persist: forte (4096^2 fixo) e fraca (pixels/bloco fixo)."""
    c = df[df["Modo"] == "CUDA"]
    f = c[c["caso"] == "G_forte"].sort_values("PBlocks")
    w = c[c["caso"] == "G_fraca"].sort_values("PBlocks")
    if f.empty and w.empty: return
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    linhas = []
    if not f.empty:
        n = f["PBlocks"].values; t = f["T_Med_Glob"].values
        p = n / n[0]; s = t[0] / t; e = s / p
        kf = [(1 / si - 1 / pi) / (1 - 1 / pi) if pi > 1 else float("nan") for si, pi in zip(s, p)]
        axs[0].plot(n, s, "o-", label="medido"); axs[0].plot(n, p, "--", label="ideal")
        axs[1].plot(n, e, "o-", label="forte")
        axs[2].plot(n, kf, "o-")
        for i in range(len(n)):
            linhas.append(dict(tipo="forte", blocos=int(n[i]), resolucao=f["Resolucao"].iloc[i], tempo_s=t[i],
                               speedup=s[i], eficiencia=e[i], karp_flatt=kf[i]))
    if not w.empty:
        n = w["PBlocks"].values; t = w["T_Med_Glob"].values
        e = t[0] / t
        axs[1].plot(n, e, "s-", label="fraca")
        for i in range(len(n)):
            linhas.append(dict(tipo="fraca", blocos=int(n[i]), resolucao=w["Resolucao"].iloc[i], tempo_s=t[i],
                               speedup=float("nan"), eficiencia=e[i], karp_flatt=float("nan")))
    axs[0].set(xlabel="Blocos persistentes", ylabel="Speedup vs. 1 bloco", title="Escalabilidade forte (4096^2)", xscale="log", yscale="log")
    axs[1].set(xlabel="Blocos persistentes", ylabel="Eficiencia", title="Eficiencia forte e fraca", xscale="log")
    axs[2].set(xlabel="Blocos persistentes", ylabel="Fracao serial (Karp-Flatt)", title="Karp-Flatt (forte)", xscale="log")
    for a in axs: a.grid(alpha=.3)
    axs[0].legend(); axs[1].legend()
    pd.DataFrame(linhas).round(4).to_csv(OUT / "escalabilidade_blocos.csv", index=False)
    salvar(fig, "G_escalabilidade_blocos.png")


def comparar_abordagens(ta):
    """Speedup de cada abordagem sobre o serial do proprio hardware (Secao 10)."""
    if ta.empty: return
    linhas = [dict(abordagem="CUDA (melhor config.)", config=ta.loc[ta["T_Med_Glob"].idxmin(), "config"],
                   tempo_s=ta["T_Med_Glob"].min(), seq_s=ta["seq_media"].iloc[0])]
    try:
        if os.path.exists(CSV_MPI):
            m = pd.read_csv(CSV_MPI); m.columns = [c.strip() for c in m.columns]
            m["T_Med_Glob"] = pd.to_numeric(m["T_Med_Glob"], errors="coerce")
            seq = m[(m["Modo"].astype(str).str.strip() == "Sequencial") & (m["baseline_key"] == "A_padrao_4096")]["T_Med_Glob"].mean()
            par = m[(m["Modo"].astype(str).str.strip() == "MPI") & (m["caso"] == "A_padrao")]
            if len(par):
                r = par.loc[par["T_Med_Glob"].idxmin()]
                linhas.append(dict(abordagem="MPI (melhor config.)", config=f'{r["Estrategia"]} P={r["Procs"]}',
                                   tempo_s=r["T_Med_Glob"], seq_s=seq))
        if os.path.exists(CSV_OMP):
            o = pd.read_csv(CSV_OMP); o.columns = [c.strip() for c in o.columns]
            o["T_Med_Glob"] = pd.to_numeric(o["T_Med_Glob"], errors="coerce")
            par = o[(o["Modo"].astype(str).str.strip() == "Paralelo") & (o["caso"] == "A_padrao_sem_simetria")]
            seq = o[(o["Modo"].astype(str).str.strip() == "Sequencial") & (o["caso"].astype(str).str.startswith("A_padrao"))]["T_Med_Glob"].mean()
            if len(par):
                r = par.loc[par["T_Med_Glob"].idxmin()]
                linhas.append(dict(abordagem="OpenMP (melhor config.)", config=f'{r["Escalonamento"]} T={r["Threads"]}',
                                   tempo_s=r["T_Med_Glob"], seq_s=seq))
    except Exception as e:
        print("[aviso] comparacao com OpenMP/MPI incompleta:", e)
    r = pd.DataFrame(linhas)
    r["speedup"] = r["seq_s"] / r["tempo_s"]
    r.round(4).to_csv(OUT / "comparacao_abordagens.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.bar(r["abordagem"], r["speedup"]); ax.set_ylabel("Speedup vs. serial (mesmo hardware)")
    ax.set_title("Regiao padrao 4096x4096 - comparacao entre abordagens"); ax.grid(alpha=.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    salvar(fig, "comparacao_abordagens.png")


def main():
    df = carregar()
    base = baselines(df)
    ta, tb = tabela(df, base, "A_padrao"), tabela(df, base, "B_cavalos")
    graf_A(ta); graf_B(tb); graf_C(df, base); graf_D(df); graf_E(df, base); graf_F(df, base, ta); graf_G(df)
    comparar_abordagens(ta)

    nsm = None
    gpu = df.loc[df["Modo"] == "CUDA", "GPU"].dropna().astype(str)
    if len(gpu):
        m = re.search(r"(\d+) SMs", gpu.iloc[0]); nsm = int(m.group(1)) if m else None
    cols = ["caso", "config", "Resolucao", "Simetria", "Atalho", "T_Med_Glob", "seq_media", "speedup", "T_H2D", "T_Kernel",
            "T_D2H", "pct_d2h", "FBC_Bloco", "FBC_SM", "Efic_SIMT", "Gpix_s"]
    casos = ("A_padrao", "B_cavalos", "C_escala", "F_simetria", "F_atalho", "F_sim_atalho")
    partes = [x[cols] for x in (tabela(df, base, c) for c in casos) if not x.empty]
    if partes:
        res = pd.concat(partes, ignore_index=True)
        if nsm:
            res["efic_por_SM"] = res["speedup"] / nsm
            print(f"Eficiencia = speedup / {nsm} SMs (para nucleos CUDA, use a coluna Efic_Nucleos do CSV).")
        res.round(4).to_csv(OUT / "tabela_resumo_cuda.csv", index=False)
        print("Gerado: tabela_resumo_cuda.csv")
    v = df[df["caso"].str.startswith("V_")]
    if not v.empty:
        print("\nCorretude:", (v["Aprovado"] == "Sim").sum(), "aprovadas de", len(v))


if __name__ == "__main__":
    main()
