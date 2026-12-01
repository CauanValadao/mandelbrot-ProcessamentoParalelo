#!/usr/bin/env python3
"""
Compara byte a byte a saida serial (CPU) com cada configuracao CUDA
(kernel, bloco, chunk, streams, blocos persistentes, atalho), inclusive resolucoes
que nao sao multiplas do bloco.

Uso: python verificar_corretude_cuda.py [--res 1000] [--preset cavalos]
"""
import argparse
import filecmp
import os
import subprocess
import sys

EXE = os.path.abspath("./mandelbrot_cuda.exe")
BIN_SEQ = "saida/mandelbrot_sequencial.bin"
BIN_PAR = "saida/mandelbrot_cuda.bin"

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=1000)
ap.add_argument("--preset", default="cavalos")
args = ap.parse_args()

os.makedirs("saida", exist_ok=True)


def rodar(extra):
    base = ["--preset", args.preset, "--res", str(args.res), "--salvar", "--runs", "1",
            "--csv", "saida/_verificacao_cuda.csv"]
    cmd = [EXE, *base, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("Erro ao executar:", " ".join(cmd), "\n", r.stdout[-1500:], r.stderr[-1500:])
        sys.exit(1)


print("Gerando referencia serial...")
rodar(["--modo", "seq"])

# (kernel, BX, BY, chunk, streams, extras)
configs = [
    ("pixel",   "16", "16", 1, 1, []),
    ("pixel",   "32", "8",  1, 1, []),
    ("pixel",   "8",  "8",  1, 4, []),
    ("pixel",   "16", "16", 1, 1, ["--atalho"]),
    ("persist", "16", "16", 1, 1, []),
    ("persist", "16", "16", 16, 1, []),
    ("persist", "32", "16", 4, 4, []),
    ("persist", "16", "16", 4, 1, ["--pblocks", "3"]),
    ("persist", "16", "16", 1, 1, ["--atalho"]),
]
falhas = 0
for kernel, bx, by, chunk, streams, extra in configs:
    rodar(["--modo", "cuda", "--kernel", kernel, "--bloco", bx, by, "--chunk", str(chunk),
           "--streams", str(streams), *extra])
    ok = filecmp.cmp(BIN_SEQ, BIN_PAR, shallow=False)
    falhas += (not ok)
    print(f"{'OK  ' if ok else 'FALHA'} {kernel:7s} bloco={bx}x{by} chunk={chunk:<3} streams={streams} {' '.join(extra)}")

if falhas:
    print(f"\n{falhas} combinacao(oes) divergiram. Secao 5.5 admite ate 0,01% dos pixels com diferenca <= 1; "
          "verifique FMA (compile sem -DGPU_FMA e com -ffp-contract=off no host).")
else:
    print("\nSUCESSO: todas as saidas sao identicas a versao serial.")
sys.exit(1 if falhas else 0)
