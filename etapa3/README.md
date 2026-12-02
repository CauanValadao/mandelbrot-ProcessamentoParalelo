# Benchmark de Geração do Conjunto de Mandelbrot (Escape-Time) — CUDA (Etapa 3)

**Universidade Estadual de Santa Cruz (UESC)**
**Disciplina:** DEC107 — Processamento Paralelo

**Autores:**
- Cauan Mendonça Valadão — Matrícula 202410121
- Pedro Henrique Soares Magalhães — Matrícula 202410129

## Descrição

Implementação em GPU (CUDA) da geração do conjunto de Mandelbrot pelo método de escape-time, em continuidade às Etapas 1 (OpenMP) e 2 (MPI). O programa possui dois kernels (`pixel`: uma thread por pixel; `persist`: fila persistente de trabalho com reserva atômica por warp) e uma versão serial na CPU usada como referência para speedup e corretude.

## Estrutura

| Arquivo | Função |
|---|---|
| `src/mandelbrot_cuda.cu` | Código-fonte (serial, kernels CUDA, medição e métricas) |
| `runCUDA.py` | Orquestra os benchmarks (casos V, A–G e baselines seriais) e gera `saida/resultados_cuda.csv` |
| `verificar_corretude_cuda.py` | Compara byte a byte a saída serial com várias configurações CUDA |
| `analisar_cuda.py` | Gera gráficos e tabelas a partir dos CSVs (pasta `graficos_cuda/`) |
| `Relatorio_3.pdf` | Relatório da Etapa 3 |

## Requisitos

- GPU NVIDIA e CUDA Toolkit (`nvcc`)
- Compilador host (MSVC no Windows)
- Python 3 com `pandas`, `matplotlib` e (opcional) `scipy`

## Como executar

```bash
# Compilar
nvcc -O3 -arch=native -o mandelbrot_cuda.exe src/mandelbrot_cuda.cu

# Verificar corretude (serial x CUDA)
python verificar_corretude_cuda.py

# Rodar todos os benchmarks (compila automaticamente)
python runCUDA.py

# Rodar apenas alguns casos, sem recompilar
python runCUDA.py --no-compile --apenas A,B

# Gerar gráficos e tabelas
python analisar_cuda.py
```

Resultados em `saida/` e gráficos em `graficos_cuda/`.

## Nota de Transparência sobre o Uso de IA

Declaramos que este projeto contou com o auxílio das ferramentas de IA **ChatGPT, Claude e NotebookLM** exclusivamente para as tarefas de:

- auxílio na implementação e depuração dos kernels CUDA, intrínsecas IEEE-754 sem FMA e suporte a streams (`mandelbrot_cuda.cu`) — ChatGPT/Claude;
- auxílio nas rotinas de suporte, validação (`--comparar`), medição com `cudaEvent` e instrumentação de métricas (`--fbc`, eficiência SIMT e exportação CSV) — ChatGPT/Claude;
- geração de scripts base para automação dos benchmarks e testes de corretude (`runCUDA.py` e `verificar_corretude_cuda.py`), além da geração de gráficos e tabelas — Claude;
- verificação de inconsistências e revisão textual das seções de análise — NotebookLM.

Como autores, atestamos que revisamos, testamos e validamos criticamente todo o conteúdo gerado, assumindo total e exclusiva responsabilidade pela correção lógica do código, precisão dos relatórios de desempenho e integridade acadêmica do material entregue.

Cauan Mendonça Valadão – 01/12/2026
Pedro Henrique Soares Magalhães – 01/12/2026
