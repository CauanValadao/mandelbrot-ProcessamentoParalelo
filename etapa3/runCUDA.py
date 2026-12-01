#!/usr/bin/env python3
"""
Orquestrador CUDA - DEC107 (Etapa 3).

Casos:
  V  corretude (--comparar)
  A  regiao padrao 4096^2: varredura de bloco (pixel) e persist
  B  cavalos-marinhos: pixel x persist (chunks), com --fbc
  C  escala do problema: 4096^2, 8192^2, 16384^2
  D  efeito do chunk (persist, cavalos-marinhos)
  E  streams (sobreposicao calculo x D2H)
  F  bonus: simetria e atalho cardioide/bulbo (fora dos casos oficiais)
  G  escalabilidade forte e fraca variando o n. de blocos do persist
  baselines  serial na CPU (base de Speedup/Eficiencia)

Ambiente: NVCC, CUDA_ARCH (ex.: sm_86; padrao -arch=native), NVCC_EXTRA, GPU_DEVICE.
Uso: python runCUDA.py [--no-compile] [--apenas V,A,B,C,D,E,F,G,baselines] [--sem-baselines-grandes]
"""
import argparse
import csv
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

os.makedirs("saida", exist_ok=True)

SRC_FILE = "src/mandelbrot_cuda.cu"
BIN_FILE = os.path.abspath("./mandelbrot_cuda.exe")
PROGRAM_CSV = "saida/benchmark_cuda.csv"
MASTER_CSV = "saida/resultados_cuda.csv"

NVCC = os.environ.get("NVCC", "nvcc")
DEVICE = os.environ.get("GPU_DEVICE", "0")

REGIAO_PADRAO = dict(preset="vista", max_iter=1000)
REGIAO_CAVALOS = dict(preset="cavalos", max_iter=5000)

BLOCOS_A = [(8, 8), (16, 8), (32, 4), (16, 16), (32, 8), (32, 16), (32, 32)]
PERSIST_THREADS = [(16, 8), (16, 16), (32, 16)]
CHUNKS_D = [1, 2, 4, 8, 16, 32, 64]
RES_C = [4096, 8192, 16384]
STREAMS_E = [1, 2, 4, 8]
FRACOES_G = [1 / 64, 1 / 16, 1 / 4, 1]    # escala fraca: trabalho e blocos proporcionais

# nome: (cfg, repeticoes, runs por repeticao)
BASELINES = {
    "A_padrao_4096":   (dict(REGIAO_PADRAO, res=4096),   10, 3),
    "B_cavalos_4096":  (dict(REGIAO_CAVALOS, res=4096),  10, 3),
    "C_padrao_8192":   (dict(REGIAO_PADRAO, res=8192),    3, 1),
    "C_padrao_16384":  (dict(REGIAO_PADRAO, res=16384),   2, 1),
}

RUN_COUNT_GPU = 30
RUN_COUNT_GPU_BIG = 10    # 16384^2
RUN_COUNT_G = 5


def compilar():
    cmd = [NVCC, "-O3"]
    arch = os.environ.get("CUDA_ARCH")
    cmd.append(f"-arch={arch}" if arch else "-arch=native")
    if platform.system() != "Windows":
        cmd += ["-Xcompiler", "-ffp-contract=off"]    # serial sem FMA, igual ao kernel
    cmd += shlex.split(os.environ.get("NVCC_EXTRA", ""))
    cmd += ["-o", BIN_FILE, SRC_FILE]
    print("Compilando:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("Erro de compilacao:\n", r.stdout, r.stderr)
        sys.exit(1)
    print("Compilado com sucesso.\n")


def registrar_ambiente():
    def cmd(c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return "indisponivel"
    smi = cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"])
    nv = [l for l in cmd([NVCC, "--version"]).splitlines() if l.strip()]
    linhas = [
        f"SO: {platform.platform()}",
        f"CPU: {platform.processor()}",
        f"Nucleos logicos (CPU): {os.cpu_count()}",
        f"Python: {platform.python_version()}",
        f"nvidia-smi (nome, driver, memoria, compute cap): {smi}",
        f"nvcc: {nv[-1] if nv else 'indisponivel'}",
        f"gcc: {(cmd(['gcc', '--version']).splitlines() or ['indisponivel'])[0]}",
        "Flags: -O3 -arch=native (ou CUDA_ARCH) -Xcompiler -ffp-contract=off (double, sem FMA)",
        f"RUN_COUNT_GPU={RUN_COUNT_GPU} RUN_COUNT_GPU_BIG={RUN_COUNT_GPU_BIG} RUN_COUNT_G={RUN_COUNT_G} "
        f"BASELINES={ {k: v[1:] for k, v in BASELINES.items()} }",
    ]
    with open("saida/ambiente_cuda.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("Ambiente registrado em saida/ambiente_cuda.txt")


def blocos_persist():
    """(n. de SMs, blocos do persist por ocupacao maxima) via --info."""
    r = subprocess.run([BIN_FILE, "--info", "--kernel", "persist", "--bloco", "16", "16", "--device", DEVICE],
                       capture_output=True, text=True)
    m = re.search(r"SMs=(\d+) blocos_persist=(\d+)", r.stdout)
    if not m:
        sys.exit("Nao foi possivel obter SMs/blocos via --info:\n" + r.stdout + r.stderr)
    return int(m.group(1)), int(m.group(2))


def _ler_linhas():
    if not os.path.exists(PROGRAM_CSV):
        return []
    with open(PROGRAM_CSV, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def rodar_um(nome, cfg, modo="cuda", kernel="pixel", bloco=(16, 16), chunk=1, streams=1, runs=1,
             comparar=False, fbc=False, simetria=False, atalho=False, pblocks=0, timeout=14400):
    args = ["--preset", cfg["preset"], "--res", str(cfg["res"]), "--max-iter", str(cfg["max_iter"]),
            "--nome", nome, "--runs", str(runs), "--modo", modo, "--csv", PROGRAM_CSV]
    if modo == "cuda":
        args += ["--kernel", kernel, "--bloco", str(bloco[0]), str(bloco[1]), "--chunk", str(chunk),
                 "--streams", str(streams), "--device", DEVICE]
        if pblocks: args += ["--pblocks", str(pblocks)]
        if atalho: args += ["--atalho"]
        if comparar: args += ["--comparar"]
        if fbc: args += ["--fbc"]
    if simetria: args += ["--simetria"]
    comando = [BIN_FILE, *args]

    antes = len(_ler_linhas())
    t0 = time.time()
    r = subprocess.run(comando, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    if r.returncode != 0:
        print("### Falha na execucao ###\nCMD:", " ".join(comando), "\nSTDOUT:\n", r.stdout[-2000:],
              "\nSTDERR:\n", r.stderr[-2000:])
        raise RuntimeError(f"Processo terminou com codigo {r.returncode}")
    linhas = _ler_linhas()
    if len(linhas) <= antes:
        print(r.stdout[-2000:])
        raise RuntimeError("Nenhuma linha nova em " + PROGRAM_CSV)
    print(f"  [{modo:4s}] {kernel:<7} bloco={bloco[0]}x{bloco[1]:<3} C={chunk:<5} S={streams} "
          f"P={pblocks:<4} res={cfg['res']:<6} tempo_wall={dt:8.2f}s")
    return linhas[-1]


class Coletor:
    def __init__(self):
        self.linhas = []

    def registrar(self, linha, caso, baseline_key, extra=None):
        linha = {k.strip(): (v or "").strip() for k, v in linha.items()}
        linha["caso"] = caso
        linha["baseline_key"] = baseline_key
        if extra:
            linha.update(extra)
        self.linhas.append(linha)

    def salvar(self, path=MASTER_CSV):
        if not self.linhas:
            print("Nada para salvar.")
            return
        todas = list(self.linhas)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", newline="") as f:
                todas = list(csv.DictReader(f)) + todas
        colunas = list(dict.fromkeys(k for row in todas for k in row.keys()))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=colunas)
            w.writeheader()
            w.writerows(todas)
        print(f"\n{len(self.linhas)} novas linhas anexadas em '{path}'.")


def rodar_baselines(col, grandes=True):
    for key, (cfg, reps, runs) in BASELINES.items():
        if not grandes and cfg["res"] > 4096:
            continue
        print(f"\n=== Baseline serial: {key} ({reps} execucoes x run_count={runs}) ===")
        for rep in range(1, reps + 1):
            l = rodar_um(key, cfg, modo="seq", runs=runs)
            col.registrar(l, key, key, {"repeticao": rep})


def rodar_corretude(col):
    print("\n=== CASO V: corretude (--comparar) ===")
    configs = [("pixel", (16, 16), 1, 1), ("pixel", (32, 8), 1, 1), ("pixel", (8, 8), 1, 4),
               ("persist", (16, 16), 1, 1), ("persist", (16, 16), 16, 1), ("persist", (32, 16), 4, 4)]
    # 1000 e 1023 nao sao multiplos do bloco: testa os limites
    for cfg, nome in ((dict(REGIAO_CAVALOS, res=1024), "V_cavalos_1024"),
                      (dict(REGIAO_PADRAO, res=1000), "V_vista_1000"),
                      (dict(REGIAO_PADRAO, res=1023), "V_vista_1023")):
        for kernel, bloco, chunk, streams in configs:
            l = rodar_um(nome, cfg, kernel=kernel, bloco=bloco, chunk=chunk, streams=streams, comparar=True)
            col.registrar(l, nome, "")
    for kernel in ("pixel", "persist"):
        l = rodar_um("V_simetria_1000", dict(REGIAO_PADRAO, res=1000), kernel=kernel, comparar=True, simetria=True)
        col.registrar(l, "V_simetria_1000", "")
        l = rodar_um("V_atalho_1000", dict(REGIAO_PADRAO, res=1000), kernel=kernel, comparar=True, atalho=True)
        col.registrar(l, "V_atalho_1000", "")
    l = rodar_um("V_pblocks_1000", dict(REGIAO_PADRAO, res=1000), kernel="persist", comparar=True, pblocks=3)
    col.registrar(l, "V_pblocks_1000", "")
    for cfg, nome in ((dict(REGIAO_PADRAO, res=4096), "V_vista_4096"),
                      (dict(REGIAO_CAVALOS, res=4096), "V_cavalos_4096")):
        for kernel in ("pixel", "persist"):
            l = rodar_um(nome, cfg, kernel=kernel, comparar=True)
            col.registrar(l, nome, "")
    for kernel in ("pixel", "persist"):
        l = rodar_um("V_atalho_4096", dict(REGIAO_PADRAO, res=4096), kernel=kernel, comparar=True, atalho=True)
        col.registrar(l, "V_atalho_4096", "")


def rodar_escalabilidade_blocos(col):
    nsm, total = blocos_persist()
    print(f"\n=== CASO G: escalabilidade por n. de blocos (SMs={nsm}, blocos maximos={total}) ===")
    n, forte = 1, []
    while n < total:
        forte.append(n)
        n *= 2
    forte.append(total)
    print("-- forte: regiao padrao 4096^2, blocos variando")
    for nb in forte:
        l = rodar_um("G_forte", dict(REGIAO_PADRAO, res=4096), kernel="persist", chunk=1,
                     runs=RUN_COUNT_G, pblocks=nb)
        col.registrar(l, "G_forte", "")
    print("-- fraca: pixels por bloco constante")
    for f in FRACOES_G:
        nb, res = max(1, round(total * f)), int(round(4096 * math.sqrt(f)))
        l = rodar_um("G_fraca", dict(REGIAO_PADRAO, res=res), kernel="persist", chunk=1,
                     runs=RUN_COUNT_G, pblocks=nb)
        col.registrar(l, "G_fraca", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--apenas", default=None, help="lista: V,A,B,C,D,E,F,G,baselines")
    ap.add_argument("--sem-baselines-grandes", action="store_true", help="pula serial em 8192^2 e 16384^2")
    args = ap.parse_args()
    apenas = set(args.apenas.split(",")) if args.apenas else None

    if not apenas:    # execucao completa: nao misturar com resultados antigos
        for path in (PROGRAM_CSV, MASTER_CSV):
            if os.path.exists(path):
                bak = path + f".bak.{int(time.time())}"
                shutil.move(path, bak)
                print(f"'{path}' movido para '{bak}'.")

    if not args.no_compile:
        compilar()
    registrar_ambiente()
    col = Coletor()
    cfgA, cfgB = dict(REGIAO_PADRAO, res=4096), dict(REGIAO_CAVALOS, res=4096)

    try:
        if not apenas or "V" in apenas:
            rodar_corretude(col)
        if not apenas or "baselines" in apenas:
            rodar_baselines(col, grandes=not args.sem_baselines_grandes)

        if not apenas or "A" in apenas:
            print("\n=== CASO A: regiao padrao (varredura de bloco) ===")
            for bloco in BLOCOS_A:
                l = rodar_um("A_padrao", cfgA, kernel="pixel", bloco=bloco, runs=RUN_COUNT_GPU, fbc=True)
                col.registrar(l, "A_padrao", "A_padrao_4096")
            for bloco in PERSIST_THREADS:
                l = rodar_um("A_padrao", cfgA, kernel="persist", bloco=bloco, chunk=1, runs=RUN_COUNT_GPU, fbc=True)
                col.registrar(l, "A_padrao", "A_padrao_4096")

        if not apenas or "B" in apenas:
            print("\n=== CASO B: cavalos-marinhos ===")
            for bloco in ((16, 16), (32, 8), (32, 32)):
                l = rodar_um("B_cavalos", cfgB, kernel="pixel", bloco=bloco, runs=RUN_COUNT_GPU, fbc=True)
                col.registrar(l, "B_cavalos", "B_cavalos_4096")
            for chunk in (1, 4, 16):
                l = rodar_um("B_cavalos", cfgB, kernel="persist", bloco=(16, 16), chunk=chunk, runs=RUN_COUNT_GPU, fbc=True)
                col.registrar(l, "B_cavalos", "B_cavalos_4096")

        if not apenas or "C" in apenas:
            print("\n=== CASO C: escala do problema ===")
            for kernel in ("pixel", "persist"):
                for res in RES_C:
                    runs = RUN_COUNT_GPU if res <= 8192 else RUN_COUNT_GPU_BIG
                    base = "A_padrao_4096" if res == 4096 else f"C_padrao_{res}"
                    l = rodar_um("C_escala", dict(REGIAO_PADRAO, res=res), kernel=kernel, bloco=(16, 16),
                                 chunk=1, runs=runs)
                    col.registrar(l, "C_escala", base)

        if not apenas or "D" in apenas:
            print("\n=== CASO D: efeito do chunk (persist, cavalos-marinhos) ===")
            for chunk in CHUNKS_D:
                l = rodar_um("D_chunk", cfgB, kernel="persist", bloco=(16, 16), chunk=chunk, runs=RUN_COUNT_GPU, fbc=True)
                col.registrar(l, "D_chunk", "B_cavalos_4096")

        if not apenas or "E" in apenas:
            print("\n=== CASO E: streams ===")
            for cfg, base in ((cfgA, "A_padrao_4096"), (dict(REGIAO_PADRAO, res=8192), "C_padrao_8192")):
                for s in STREAMS_E:
                    l = rodar_um("E_streams", cfg, kernel="pixel", bloco=(16, 16), streams=s, runs=RUN_COUNT_GPU)
                    col.registrar(l, "E_streams", base)

        if not apenas or "F" in apenas:
            print("\n=== CASO F: bonus (simetria e atalho) ===")
            for kernel in ("pixel", "persist"):
                for caso, sim, atl in (("F_simetria", True, False), ("F_atalho", False, True), ("F_sim_atalho", True, True)):
                    l = rodar_um(caso, cfgA, kernel=kernel, bloco=(16, 16), runs=RUN_COUNT_GPU, simetria=sim, atalho=atl)
                    col.registrar(l, caso, "A_padrao_4096")

        if not apenas or "G" in apenas:
            rodar_escalabilidade_blocos(col)
    finally:
        col.salvar()    # salva o que foi coletado mesmo se algo falhar

    reprov = [l for l in col.linhas if l.get("Aprovado") == "Nao"]
    if reprov:
        print("\n!!! CORRETUDE REPROVADA em:")
        for l in reprov:
            print("   ", l["caso"], l["Kernel"], f'{l["BlocoX"]}x{l["BlocoY"]}', "chunk=", l["Chunk"], "streams=", l["Streams"])
    else:
        print("\nTodas as checagens de corretude realizadas foram aprovadas.")
    print("Concluido.")


if __name__ == "__main__":
    main()
