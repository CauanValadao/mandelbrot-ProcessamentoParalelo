// DEC107 - Etapa 3: Mandelbrot (escape-time) em CUDA
//
// Kernels (--kernel):
//   pixel   : 1 thread por pixel, bloco 2D (--bloco BX BY)
//   persist : fila persistente; cada warp reserva 32*chunk pixels com 1 atomicAdd
// Opcoes:
//   --streams S   faixas de linhas com kernel + D2H sobrepostos (memoria pinned)
//   --pblocks N   n. de blocos do persist (padrao: ocupacao maxima); serve p/ escalabilidade
//   --simetria    calcula meia imagem (bonus, desligado por padrao)
//   --atalho      testa cardioide/bulbo antes de iterar (bonus, desligado por padrao)
//   --fbc         mede FBC_Bloco, FBC_SM e Efic_SIMT em uma execucao extra (nao cronometrada)
//   --info        imprime n. de SMs e de blocos do persist e sai
//
// Tempo total = H2D + kernel + D2H. Alocacao (T_Alloc) e escrita em disco (T_Escrita) ficam fora.
// FBC_Bloco = (Tmax-Tmin)/Tmax do tempo de vida dos blocos (clock64)
// FBC_SM    = (Wmax-Wmin)/Wmax das iteracoes executadas por SM
// Efic_SIMT = iteracoes uteis / (32 * max do warp); 1 = sem divergencia
//
// nvcc -O3 -arch=native -Xcompiler -ffp-contract=off -o mandelbrot_cuda.exe src/mandelbrot_cuda.cu
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <climits>
#include <chrono>
#include <cuda_runtime.h>

#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define MKDIR(p) mkdir(p, 0755)
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "Erro CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

typedef unsigned long long ull;
enum { MODO_SEQ = 0, MODO_CUDA = 1 };
enum { K_PIXEL = 1, K_PERSIST = 2 };
#define MAXS 16

typedef struct {
    char   cenario[32];
    double re_min, re_max, im_min, im_max;
    int    width, height, max_iter;
    int    modo, kernel, bx, by, chunk, streams, pblocks, sim, atalho;
    int    runs, warmup, seq_runs, comparar, salvar, fbc, pageable, device, info;
    char   csv[160];
} Params;

typedef struct { double total, h2d, kern, d2h; } TG;
typedef struct { double acuracia; long long iguais, diferentes, alem_tol; int aprovado; } Comparacao;
typedef struct { double fbc_bloco, fbc_sm, efic_simt; int valido; } Metr;
typedef struct { ull *useful, *issued, *sm_work; long long *blk_cyc; int nsm; } MetDev;
typedef struct { double *cr, *ci; int *img; ull *cnt; } DevBuf;
typedef struct { int w, h, j0, nrows, sim, atalho, max_iter, chunk; } KArgs;

static int g_pblocks = 1;   // blocos do kernel persistente

static double agora(void) {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------- kernels ----------------------------

// Sem FMA por padrao (intrinsecas _rn): mesma aritmetica do serial
__device__ __forceinline__ double my_dmul(double a, double b) {
#ifdef GPU_FMA
    return a * b;
#else
    return __dmul_rn(a, b);
#endif
}
__device__ __forceinline__ double my_dadd(double a, double b) {
#ifdef GPU_FMA
    return a + b;
#else
    return __dadd_rn(a, b);
#endif
}
__device__ __forceinline__ double my_dsub(double a, double b) {
#ifdef GPU_FMA
    return a - b;
#else
    return __dsub_rn(a, b);
#endif
}

// Cardioide principal e bulbo de periodo 2; a margem evita classificar pontos de fronteira como interiores
__device__ __forceinline__ bool dentro_regioes_conhecidas(double x, double y) {
    const double margem = 1.0e-14;
    const double y2 = my_dmul(y, y);
    const double xm = my_dsub(x, 0.25);
    const double q = my_dadd(my_dmul(xm, xm), y2);
    if (my_dmul(q, my_dadd(q, xm)) < my_dsub(my_dmul(0.25, y2), margem)) return true;
    const double xp = my_dadd(x, 1.0);
    return my_dadd(my_dmul(xp, xp), y2) < my_dsub(0.0625, margem);
}

__device__ __forceinline__ int escape_gpu(double cr, double ci, int max_iter, int atalho, int *iter_exec) {
    if (atalho && dentro_regioes_conhecidas(cr, ci)) {
        *iter_exec = 0;
        return max_iter;
    }
    // Reusa zr^2 e zi^2 entre o teste de escape e a proxima iteracao (resultado identico ao laco ingenuo)
    double zr = 0.0, zi = 0.0, zr2 = 0.0, zi2 = 0.0;
    int k;
    for (k = 0; k < max_iter; k++) {
        zi = my_dadd(my_dmul(my_dadd(zr, zr), zi), ci);
        zr = my_dadd(my_dsub(zr2, zi2), cr);
        zr2 = my_dmul(zr, zr);
        zi2 = my_dmul(zi, zi);
        if (my_dadd(zr2, zi2) > 4.0) break;
    }
    *iter_exec = k;
    return k;
}

__device__ __forceinline__ void gravar(int *img, const KArgs &a, int i, int j, int k) {
    img[(size_t)j * a.w + i] = k;
    if (a.sim) { int jm = a.h - 1 - j; if (jm != j) img[(size_t)jm * a.w + i] = k; }
}

// Todas as threads do bloco devem chegar aqui (shuffle com mascara total)
__device__ __forceinline__ void metricas_fim(const MetDev &m, long long tot, long long t0) {
    long long s = tot, mx = tot;
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, o);
        long long v = __shfl_down_sync(0xffffffffu, mx, o);
        mx = v > mx ? v : mx;
    }
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __syncthreads();
    long long t1 = clock64();
    if ((tid & 31) == 0) {
        atomicAdd(m.useful, (ull)s);
        atomicAdd(m.issued, (ull)mx * 32ull);
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if ((int)smid < m.nsm) atomicAdd(&m.sm_work[smid], (ull)s);
    }
    if (tid == 0) m.blk_cyc[(size_t)blockIdx.y * gridDim.x + blockIdx.x] = t1 - t0;
}

template <bool M>
__global__ void k_pixel(const double *__restrict__ cr, const double *__restrict__ ci, int *img,
                        KArgs a, MetDev m) {
    long long t0 = M ? clock64() : 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int jj = blockIdx.y * blockDim.y + threadIdx.y;
    long long tot = 0;
    if (i < a.w && jj < a.nrows) {
        int j = a.j0 + jj, it;
        int k = escape_gpu(cr[i], ci[j], a.max_iter, a.atalho, &it);
        gravar(img, a, i, j, k);
        tot = it;
    }
    if (M) metricas_fim(m, tot, t0);
}

// Uma reserva atomica por warp; lanes processam pixels contiguos
template <bool M>
__global__ void k_persist(const double *__restrict__ cr, const double *__restrict__ ci, int *img,
                          KArgs a, ull *counter, MetDev m) {
    long long t0 = M ? clock64() : 0;
    const ull total = (ull)a.w * (ull)a.nrows;
    const ull tile = (ull)a.chunk * 32ull;
    const unsigned wu = (unsigned)a.w;
    const int lane = threadIdx.x & 31;
    long long tot = 0;
    for (;;) {
        ull base = 0;
        if (lane == 0) base = atomicAdd(counter, tile);
        base = __shfl_sync(0xffffffffu, base, 0);
        if (base >= total) break;
        for (int c = 0; c < a.chunk; c++) {
            ull p = base + (ull)lane + (ull)c * 32ull;
            if (p >= total) break;
            unsigned pu = (unsigned)p;               // total <= INT_MAX: divisao de 32 bits
            int jj = (int)(pu / wu);
            int i = (int)(pu - (unsigned)jj * wu);
            int j = a.j0 + jj, it;
            int k = escape_gpu(cr[i], ci[j], a.max_iter, a.atalho, &it);
            gravar(img, a, i, j, k);
            tot += it;
        }
    }
    if (M) metricas_fim(m, tot, t0);
}

// ---------------------------- execucao ----------------------------

static int nblocos(const Params &p, int nrows) {
    if (p.kernel == K_PIXEL) return ((p.width + p.bx - 1) / p.bx) * ((nrows + p.by - 1) / p.by);
    return g_pblocks;
}

static void lancar(const Params &p, const DevBuf &d, int j0, int nrows, cudaStream_t s, int cidx,
                   bool metr, const MetDev &m) {
    KArgs a = {p.width, p.height, j0, nrows, p.sim, p.atalho, p.max_iter, p.chunk};
    if (p.kernel == K_PIXEL) {
        dim3 blk(p.bx, p.by), grd((p.width + p.bx - 1) / p.bx, (nrows + p.by - 1) / p.by);
        if (metr) k_pixel<true><<<grd, blk, 0, s>>>(d.cr, d.ci, d.img, a, m);
        else      k_pixel<false><<<grd, blk, 0, s>>>(d.cr, d.ci, d.img, a, m);
    } else {
        int thr = p.bx * p.by;
        if (metr) k_persist<true><<<g_pblocks, thr, 0, s>>>(d.cr, d.ci, d.img, a, d.cnt + cidx, m);
        else      k_persist<false><<<g_pblocks, thr, 0, s>>>(d.cr, d.ci, d.img, a, d.cnt + cidx, m);
    }
    CK(cudaGetLastError());
}

// H2D -> kernel -> D2H. md != NULL: modo de metricas (1 stream)
static void executar_cuda(const Params &p, const DevBuf &d, int *himg, const double *hcr, const double *hci,
                          cudaStream_t *st, cudaEvent_t *ev, TG *t, const MetDev *md) {
    const int w = p.width, h = p.height;
    const int hcalc = p.sim ? (h + 1) / 2 : h;
    MetDev nulo = {NULL, NULL, NULL, NULL, 0};
    double w0 = agora();
    if (p.streams <= 1 || md) {
        CK(cudaEventRecord(ev[0], 0));
        CK(cudaMemcpyAsync(d.cr, hcr, (size_t)w * sizeof(double), cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d.ci, hci, (size_t)h * sizeof(double), cudaMemcpyHostToDevice, 0));
        CK(cudaEventRecord(ev[1], 0));
        CK(cudaMemsetAsync(d.cnt, 0, sizeof(ull) * MAXS, 0));
        lancar(p, d, 0, hcalc, 0, 0, md != NULL, md ? *md : nulo);
        CK(cudaEventRecord(ev[2], 0));
        CK(cudaMemcpyAsync(himg, d.img, (size_t)w * h * sizeof(int), cudaMemcpyDeviceToHost, 0));
        CK(cudaEventRecord(ev[3], 0));
        CK(cudaEventSynchronize(ev[3]));
        float a, b, c;
        CK(cudaEventElapsedTime(&a, ev[0], ev[1]));
        CK(cudaEventElapsedTime(&b, ev[1], ev[2]));
        CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
        t->h2d = a / 1e3; t->kern = b / 1e3; t->d2h = c / 1e3;
    } else {
        CK(cudaMemcpy(d.cr, hcr, (size_t)w * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.ci, hci, (size_t)h * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemset(d.cnt, 0, sizeof(ull) * MAXS));
        CK(cudaDeviceSynchronize());   // streams nao-bloqueantes nao esperam o stream 0
        int base = h / p.streams, rem = h % p.streams, j0 = 0;
        for (int s = 0; s < p.streams; s++) {
            int n = base + (s < rem ? 1 : 0);
            lancar(p, d, j0, n, st[s], s, false, nulo);
            CK(cudaMemcpyAsync(himg + (size_t)j0 * w, d.img + (size_t)j0 * w, (size_t)n * w * sizeof(int),
                               cudaMemcpyDeviceToHost, st[s]));
            j0 += n;
        }
        CK(cudaDeviceSynchronize());
        t->h2d = t->kern = t->d2h = -1.0;   // etapas sobrepostas: so o total vale
    }
    t->total = agora() - w0;
}

static Metr medir_fbc(const Params &p, const DevBuf &d, int *himg, const double *hcr, const double *hci,
                      cudaStream_t *st, cudaEvent_t *ev, int nsm) {
    Params q = p; q.streams = 1;
    const int hcalc = q.sim ? (q.height + 1) / 2 : q.height, nb = nblocos(q, hcalc);
    MetDev md; md.nsm = nsm;
    CK(cudaMalloc(&md.useful, sizeof(ull))); CK(cudaMalloc(&md.issued, sizeof(ull)));
    CK(cudaMalloc(&md.sm_work, sizeof(ull) * nsm)); CK(cudaMalloc(&md.blk_cyc, sizeof(long long) * nb));
    CK(cudaMemset(md.useful, 0, sizeof(ull))); CK(cudaMemset(md.issued, 0, sizeof(ull)));
    CK(cudaMemset(md.sm_work, 0, sizeof(ull) * nsm)); CK(cudaMemset(md.blk_cyc, 0, sizeof(long long) * nb));
    TG tm;
    executar_cuda(q, d, himg, hcr, hci, st, ev, &tm, &md);
    ull useful = 0, issued = 0;
    ull *sw = (ull *)malloc(sizeof(ull) * nsm);
    long long *bc = (long long *)malloc(sizeof(long long) * nb);
    CK(cudaMemcpy(&useful, md.useful, sizeof(ull), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&issued, md.issued, sizeof(ull), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sw, md.sm_work, sizeof(ull) * nsm, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bc, md.blk_cyc, sizeof(long long) * nb, cudaMemcpyDeviceToHost));
    double bmn = 1e300, bmx = 0, wmn = 1e300, wmx = 0;
    for (int b = 0; b < nb; b++) {
        if (bc[b] <= 0) continue;
        if (bc[b] < bmn) bmn = (double)bc[b];
        if (bc[b] > bmx) bmx = (double)bc[b];
    }
    for (int s = 0; s < nsm; s++) {
        if ((double)sw[s] < wmn) wmn = (double)sw[s];
        if ((double)sw[s] > wmx) wmx = (double)sw[s];
    }
    Metr met;
    met.fbc_bloco = bmx > 0 ? (bmx - bmn) / bmx : 0.0;
    met.fbc_sm = wmx > 0 ? (wmx - wmn) / wmx : 0.0;
    met.efic_simt = issued > 0 ? (double)useful / (double)issued : 0.0;
    met.valido = 1;
    printf("FBC_Bloco=%.4f FBC_SM=%.4f Efic_SIMT=%.4f\n", met.fbc_bloco, met.fbc_sm, met.efic_simt);
    free(sw); free(bc);
    cudaFree(md.useful); cudaFree(md.issued); cudaFree(md.sm_work); cudaFree(md.blk_cyc);
    return met;
}

// ---------------------------- serial (CPU) ----------------------------

// Mesma formulacao do kernel; compilar com -ffp-contract=off (sem FMA)
static void serial_host(const Params &p, const double *cr, const double *ci, int *img, int sim) {
    const int w = p.width, h = p.height, max_iter = p.max_iter;
    const int hcalc = sim ? (h + 1) / 2 : h;
    for (int j = 0; j < hcalc; j++) {
        const double c_imag = ci[j];
        int *lin = img + (size_t)j * w;
        for (int i = 0; i < w; i++) {
            const double c_real = cr[i];
            double zr = 0.0, zi = 0.0, zr2 = 0.0, zi2 = 0.0;
            int k;
            for (k = 0; k < max_iter; k++) {
                zi = (zr + zr) * zi + c_imag;
                zr = zr2 - zi2 + c_real;
                zr2 = zr * zr;
                zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
            }
            lin[i] = k;
        }
        if (sim) { int jm = h - 1 - j; if (jm != j) memcpy(img + (size_t)jm * w, lin, (size_t)w * sizeof(int)); }
    }
}

// Aprovado: ate 0,01% de pixels diferentes, cada um por no maximo 1 (Secao 5.5)
static Comparacao comparar_matrizes(const int *par, const int *seq, int w, int h) {
    Comparacao r = {0.0, 0, 0, 0, 0};
    long long total = (long long)w * h;
    for (long long k = 0; k < total; k++) {
        if (par[k] == seq[k]) r.iguais++;
        else { r.diferentes++; if (abs(par[k] - seq[k]) > 1) r.alem_tol++; }
    }
    r.acuracia = total > 0 ? 100.0 * (double)r.iguais / (double)total : 0.0;
    double pct = total > 0 ? 100.0 * (double)r.diferentes / (double)total : 0.0;
    r.aprovado = (pct <= 0.01) && (r.alem_tol == 0);
    printf("Validacao de corretude: %s (diferentes=%lld, alem da tolerancia=%lld)\n",
           r.aprovado ? "APROVADO" : "REPROVADO", r.diferentes, r.alem_tol);
    return r;
}

// ---------------------------- saida ----------------------------

static void mapa_de_cor(int iter, int max_iter, unsigned char *r, unsigned char *g, unsigned char *b) {
    if (iter >= max_iter) { *r = 11; *g = 29; *b = 58; return; }
    double t = log(1.0 + iter) / log(1.0 + max_iter), u = 1.0 - t;
    *r = (unsigned char)(255.0 * 9.0 * u * t * t * t);
    *g = (unsigned char)(255.0 * 15.0 * u * u * t * t);
    *b = (unsigned char)(255.0 * 8.5 * u * u * u * t);
}

static void salvar_ppm(const char *nome, const int *img, int w, int h, int max_iter) {
    FILE *f = fopen(nome, "wb");
    if (!f) { printf("Erro ao abrir '%s' para escrita\n", nome); return; }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    unsigned char *lin = (unsigned char *)malloc((size_t)w * 3);
    for (int j = 0; j < h; j++) {
        for (int i = 0; i < w; i++)
            mapa_de_cor(img[(size_t)j * w + i], max_iter, &lin[3 * i], &lin[3 * i + 1], &lin[3 * i + 2]);
        fwrite(lin, 1, (size_t)w * 3, f);
    }
    free(lin);
    fclose(f);
}

// int32, row-major (Secao 5.4)
static void salvar_binario(const char *nome, const int *img, int w, int h) {
    FILE *f = fopen(nome, "wb");
    if (!f) { printf("Erro ao abrir '%s' para escrita\n", nome); return; }
    if (fwrite(img, sizeof(int32_t), (size_t)w * h, f) != (size_t)w * h) printf("Erro ao escrever '%s'\n", nome);
    fclose(f);
}

static int nucleos_por_sm(int major, int minor) {
    switch (major) {
        case 3: return 192;
        case 5: return 128;
        case 6: return (minor == 0) ? 64 : 128;
        case 7: return 64;
        case 8: return (minor == 0) ? 64 : 128;
        case 9: return 128;
        default: return 128;   // 10.x / 12.x: estimativa
    }
}

static void salvar_csv(const Params &p, const char *gpu, double t_med, double t_min, double t_max, double t_seq,
                       double sp, double ef_sm, double ef_nuc, double h2d, double kern, double d2h,
                       double t_alloc, double t_escrita, const Metr &m, const Comparacao *cmp, int tem_cmp) {
    FILE *f = fopen(p.csv, "a");
    if (!f) { printf("Erro ao abrir '%s'\n", p.csv); return; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "Modo,Cenario,Kernel,BlocoX,BlocoY,Chunk,Streams,PBlocks,Simetria,Atalho,Resolucao,MaxIter,Vezes,"
                   "T_Med_Glob,T_Min_Glob,T_Max_Glob,T_Med_Seq,Speedup,Efic_SM,Efic_Nucleos,"
                   "T_H2D,T_Kernel,T_D2H,T_Alloc,T_Escrita,FBC_Bloco,FBC_SM,Efic_SIMT,Gpix_s,"
                   "Acuracia_%%,Diferentes,Dif_Alem_Tol,Aprovado,GPU\n");
    const bool cuda = p.modo == MODO_CUDA;
    const char *kn = !cuda ? "N/A" : (p.kernel == K_PIXEL ? "Pixel" : "Persist");
    double gpix = (t_med > 0) ? (double)p.width * p.height / t_med / 1e9 : 0.0;
    fprintf(f, "%s,%s,%s,%d,%d,%d,%d,%d,%s,%s,%dx%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
               "%.6f,%.6f,%.6f,%.4f,%.4f,%lld,%lld,%s,%s\n",
            cuda ? "CUDA" : "Sequencial", p.cenario, kn, cuda ? p.bx : 0, cuda ? p.by : 0,
            cuda && p.kernel == K_PERSIST ? p.chunk : 0, cuda ? p.streams : 0,
            cuda && p.kernel == K_PERSIST ? g_pblocks : 0,
            p.sim ? "Aplicada" : "Nao", cuda && p.atalho ? "Sim" : "Nao",
            p.width, p.height, p.max_iter, p.runs,
            t_med, t_min, t_max, t_seq, sp, ef_sm, ef_nuc, h2d, kern, d2h, t_alloc, t_escrita,
            m.valido ? m.fbc_bloco : -1.0, m.valido ? m.fbc_sm : -1.0, m.valido ? m.efic_simt : -1.0, gpix,
            tem_cmp ? cmp->acuracia : 0.0, tem_cmp ? cmp->diferentes : 0LL, tem_cmp ? cmp->alem_tol : 0LL,
            tem_cmp ? (cmp->aprovado ? "Sim" : "Nao") : "N/A", gpu);
    fclose(f);
}

// ---------------------------- CLI ----------------------------

static int aplicar_preset(Params *p, const char *nome) {
    if (!strcmp(nome, "vista") || !strcmp(nome, "mapa")) {
        p->re_min = -2.0; p->re_max = 1.0; p->im_min = -1.5; p->im_max = 1.5;
        p->width = p->height = 4096; p->max_iter = 1000;
        strcpy(p->cenario, !strcmp(nome, "vista") ? "Vista_Completa" : "Mapa_Custo");
    } else if (!strcmp(nome, "cavalos")) {
        p->re_min = -0.743643887 - 1.5e-3; p->re_max = -0.743643887 + 1.5e-3;
        p->im_min = 0.131825904 - 1.5e-3;  p->im_max = 0.131825904 + 1.5e-3;
        p->width = p->height = 4096; p->max_iter = 5000;
        strcpy(p->cenario, "Cavalos_Marinhos");
    } else if (!strcmp(nome, "espiral")) {
        p->re_min = -0.16070135 - 0.004; p->re_max = -0.16070135 + 0.004;
        p->im_min = 1.0375665 - 0.004;   p->im_max = 1.0375665 + 0.004;
        p->width = p->height = 4096; p->max_iter = 3000;
        strcpy(p->cenario, "Espiral");
    } else return 0;
    return 1;
}

static void uso(void) {
    printf("Uso: mandelbrot_cuda [opcoes]\n"
           "  --preset vista|cavalos|mapa|espiral   (padrao: vista)\n"
           "  --regiao re_min re_max im_min im_max  regiao customizada\n"
           "  --res N | --width W --height H        resolucao\n"
           "  --max-iter M     --nome ROTULO        --device D (padrao 0)\n"
           "  --modo seq|cuda  (seq = serial na CPU)\n"
           "  --kernel pixel|persist                (padrao pixel)\n"
           "  --bloco BX BY    threads por bloco (BX*BY multiplo de 32, <= 1024; padrao 16 16)\n"
           "  --chunk C        pixels por lane por reserva (persist; padrao 1)\n"
           "  --pblocks N      blocos do persist (padrao: ocupacao maxima)\n"
           "  --streams S      faixas/streams para sobrepor kernel e D2H (padrao 1, max %d)\n"
           "  --simetria       calcula meia imagem (so regioes simetricas)\n"
           "  --atalho         testa cardioide/bulbo antes de iterar\n"
           "  --runs K         execucoes cronometradas (padrao 1)   --warmup W (padrao 1)\n"
           "  --seq-runs K     execucoes seriais para speedup (padrao 0)\n"
           "  --comparar       valida contra o serial (Secao 5.5)\n"
           "  --fbc            mede FBC_Bloco, FBC_SM e Efic_SIMT\n"
           "  --pageable       memoria do host nao-pinned\n"
           "  --salvar         grava PPM e binario em saida/\n"
           "  --info           imprime SMs e blocos do persist e sai\n"
           "  --csv ARQ        (padrao saida/benchmark_cuda.csv)\n", MAXS);
}

static int parse_args(int argc, char **argv, Params *p) {
    memset(p, 0, sizeof(*p));
    aplicar_preset(p, "vista");
    p->modo = MODO_CUDA; p->kernel = K_PIXEL; p->bx = 16; p->by = 16; p->chunk = 0; p->streams = 1;
    p->runs = 1; p->warmup = 1;
    strcpy(p->csv, "saida/benchmark_cuda.csv");
    int has_reg = 0, has_res = 0, has_w = 0, has_h = 0, has_it = 0, has_nome = 0;
    double reg[4] = {0}; int res = 0, w = 0, h = 0, it = 0; char nome[32] = "";
    const char *preset = "vista";
#define NEED(n) do { if (i + (n) >= argc) { printf("Faltam valores para %s\n", a); return 0; } } while (0)
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--preset")) { NEED(1); preset = argv[++i]; }
        else if (!strcmp(a, "--regiao")) { NEED(4); for (int k = 0; k < 4; k++) reg[k] = atof(argv[++i]); has_reg = 1; }
        else if (!strcmp(a, "--res")) { NEED(1); res = atoi(argv[++i]); has_res = 1; }
        else if (!strcmp(a, "--width")) { NEED(1); w = atoi(argv[++i]); has_w = 1; }
        else if (!strcmp(a, "--height")) { NEED(1); h = atoi(argv[++i]); has_h = 1; }
        else if (!strcmp(a, "--max-iter")) { NEED(1); it = atoi(argv[++i]); has_it = 1; }
        else if (!strcmp(a, "--nome")) { NEED(1); snprintf(nome, sizeof(nome), "%s", argv[++i]); has_nome = 1; }
        else if (!strcmp(a, "--device")) { NEED(1); p->device = atoi(argv[++i]); }
        else if (!strcmp(a, "--modo")) { NEED(1); p->modo = !strcmp(argv[++i], "seq") ? MODO_SEQ : MODO_CUDA; }
        else if (!strcmp(a, "--kernel")) {
            NEED(1); const char *m = argv[++i];
            if (!strcmp(m, "pixel")) p->kernel = K_PIXEL;
            else if (!strcmp(m, "persist")) p->kernel = K_PERSIST;
            else { printf("Kernel invalido: %s\n", m); return 0; }
        }
        else if (!strcmp(a, "--bloco")) { NEED(2); p->bx = atoi(argv[++i]); p->by = atoi(argv[++i]); }
        else if (!strcmp(a, "--chunk")) { NEED(1); p->chunk = atoi(argv[++i]); }
        else if (!strcmp(a, "--pblocks")) { NEED(1); p->pblocks = atoi(argv[++i]); }
        else if (!strcmp(a, "--streams")) { NEED(1); p->streams = atoi(argv[++i]); }
        else if (!strcmp(a, "--simetria")) p->sim = 1;
        else if (!strcmp(a, "--atalho")) p->atalho = 1;
        else if (!strcmp(a, "--runs")) { NEED(1); p->runs = atoi(argv[++i]); }
        else if (!strcmp(a, "--warmup")) { NEED(1); p->warmup = atoi(argv[++i]); }
        else if (!strcmp(a, "--seq-runs")) { NEED(1); p->seq_runs = atoi(argv[++i]); }
        else if (!strcmp(a, "--comparar")) p->comparar = 1;
        else if (!strcmp(a, "--fbc")) p->fbc = 1;
        else if (!strcmp(a, "--pageable")) p->pageable = 1;
        else if (!strcmp(a, "--salvar")) p->salvar = 1;
        else if (!strcmp(a, "--info")) p->info = 1;
        else if (!strcmp(a, "--csv")) { NEED(1); snprintf(p->csv, sizeof(p->csv), "%s", argv[++i]); }
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { uso(); return 0; }
        else { printf("Opcao desconhecida: %s\n", a); uso(); return 0; }
    }
#undef NEED
    if (!aplicar_preset(p, preset)) { printf("Preset invalido: %s\n", preset); return 0; }
    if (has_reg) { p->re_min = reg[0]; p->re_max = reg[1]; p->im_min = reg[2]; p->im_max = reg[3]; }
    if (has_res) p->width = p->height = res;
    if (has_w) p->width = w;
    if (has_h) p->height = h;
    if (has_it) p->max_iter = it;
    if (has_nome) snprintf(p->cenario, sizeof(p->cenario), "%s", nome);
    return 1;
}

static int validar(Params *p) {
    if (p->width < 2 || p->height < 2 || p->max_iter < 1 || p->runs < 1 || p->warmup < 0 ||
        p->seq_runs < 0 || p->chunk < 0 || p->pblocks < 0 || p->device < 0) return 0;
    if (p->re_max <= p->re_min || p->im_max <= p->im_min) return 0;
    if ((long long)p->width * p->height > (long long)INT_MAX) return 0;
    if (p->chunk == 0) p->chunk = 1;
    if (p->modo == MODO_CUDA) {
        int thr = p->bx * p->by;
        if (p->bx < 1 || p->by < 1 || thr > 1024 || thr % 32 != 0) {
            printf("Bloco invalido: BX*BY deve ser multiplo de 32 e <= 1024.\n"); return 0;
        }
        if (p->streams < 1 || p->streams > MAXS || p->streams > p->height) return 0;
    }
    int simetrica = fabs(p->im_min + p->im_max) < 1e-9;
    if (p->sim && !simetrica) { printf("Aviso: regiao nao simetrica; --simetria ignorada.\n"); p->sim = 0; }
    if (p->sim && p->modo == MODO_CUDA && p->streams > 1) { printf("Aviso: --simetria incompativel com --streams > 1; ignorada.\n"); p->sim = 0; }
    return 1;
}

// ---------------------------- main ----------------------------

int main(int argc, char **argv) {
    Params p;
    if (argc <= 1) { uso(); return 0; }
    if (!parse_args(argc, argv, &p)) return 1;
    if (!validar(&p)) { printf("Parametros invalidos.\n"); return 1; }
    const int w = p.width, h = p.height;
    MKDIR("saida");

    double *hcr = (double *)malloc((size_t)w * sizeof(double));
    double *hci = (double *)malloc((size_t)h * sizeof(double));
    for (int i = 0; i < w; i++) hcr[i] = p.re_min + ((double)i / (w - 1)) * (p.re_max - p.re_min);
    for (int j = 0; j < h; j++) hci[j] = p.im_min + ((double)j / (h - 1)) * (p.im_max - p.im_min);

    Metr nometr = {0, 0, 0, 0};

    // ---- serial ----
    if (p.modo == MODO_SEQ) {
        int *img = (int *)malloc((size_t)w * h * sizeof(int));
        printf("[%s] %dx%d max_iter=%d modo=serial runs=%d simetria=%s\n", p.cenario, w, h, p.max_iter, p.runs, p.sim ? "sim" : "nao");
        double soma = 0, mn = 1e300, mx = 0;
        for (int r = 0; r < p.runs; r++) {
            double a = agora();
            serial_host(p, hcr, hci, img, p.sim);
            double dt = agora() - a;
            soma += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
            printf("  execucao %d/%d: %.4f s\n", r + 1, p.runs, dt);
        }
        double t_esc = 0;
        if (p.salvar) {
            char fn[256]; double a = agora();
            snprintf(fn, sizeof(fn), "saida/%s_sequencial.ppm", p.cenario);
            salvar_ppm(fn, img, w, h, p.max_iter);
            salvar_binario("saida/mandelbrot_sequencial.bin", img, w, h);
            t_esc = agora() - a;
        }
        double tm = soma / p.runs;
        salvar_csv(p, "CPU", tm, mn, mx, tm, -1, -1, -1, 0, tm, 0, 0, t_esc, nometr, NULL, 0);
        printf("T_medio=%.4f s\nResultados em '%s'\n", tm, p.csv);
        free(img); free(hcr); free(hci);
        return 0;
    }

    // ---- CUDA ----
    CK(cudaSetDevice(p.device));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, p.device));
    const int nsm = prop.multiProcessorCount, cores_sm = nucleos_por_sm(prop.major, prop.minor);

    if (p.kernel == K_PERSIST || p.info) {
        int occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_persist<false>, p.bx * p.by, 0));
        g_pblocks = p.pblocks > 0 ? p.pblocks : (occ > 0 ? occ : 1) * nsm;
    }
    if (p.info) { printf("SMs=%d blocos_persist=%d\n", nsm, g_pblocks); return 0; }

    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
    char gpu[200];
    snprintf(gpu, sizeof(gpu), "%s (sm_%d%d; %d SMs; %.1f GB; driver %d.%d; CUDA %d.%d)", prop.name, prop.major, prop.minor,
             nsm, prop.totalGlobalMem / 1073741824.0, drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);
    for (char *c = gpu; *c; c++) if (*c == ',') *c = ' ';
    printf("GPU: %s | nucleos CUDA/SM (estimado): %d\n", gpu, cores_sm);

    const size_t bytes_img = (size_t)w * h * sizeof(int);
    size_t livre = 0, total_mem = 0;
    CK(cudaMemGetInfo(&livre, &total_mem));
    if (bytes_img + (size_t)(w + h) * sizeof(double) + 4096 > livre) {
        fprintf(stderr, "Memoria insuficiente na GPU: precisa de %.2f GB, livre %.2f GB.\n", bytes_img / 1073741824.0, livre / 1073741824.0);
        return 3;
    }

    // alocacao (cronometrada a parte)
    DevBuf d; int *himg;
    double a0 = agora();
    CK(cudaMalloc(&d.cr, (size_t)w * sizeof(double)));
    CK(cudaMalloc(&d.ci, (size_t)h * sizeof(double)));
    CK(cudaMalloc(&d.img, bytes_img));
    CK(cudaMalloc(&d.cnt, sizeof(ull) * MAXS));
    if (p.pageable) himg = (int *)malloc(bytes_img);
    else CK(cudaMallocHost((void **)&himg, bytes_img));
    if (!himg) { fprintf(stderr, "Falha ao alocar imagem no host\n"); return 2; }
    double t_alloc = agora() - a0;

    cudaStream_t st[MAXS]; cudaEvent_t ev[4];
    for (int s = 0; s < p.streams; s++) CK(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
    for (int e = 0; e < 4; e++) CK(cudaEventCreate(&ev[e]));

    printf("[%s] %dx%d max_iter=%d kernel=%s bloco=%dx%d chunk=%d streams=%d simetria=%s atalho=%s %s runs=%d warmup=%d\n",
           p.cenario, w, h, p.max_iter, p.kernel == K_PIXEL ? "pixel" : "persist", p.bx, p.by, p.chunk, p.streams,
           p.sim ? "sim" : "nao", p.atalho ? "sim" : "nao", p.pageable ? "pageable" : "pinned", p.runs, p.warmup);
    if (p.kernel == K_PERSIST) printf("  blocos persistentes: %d (%.2f por SM)\n", g_pblocks, (double)g_pblocks / nsm);

    TG t;
    for (int r = 0; r < p.warmup; r++) executar_cuda(p, d, himg, hcr, hci, st, ev, &t, NULL);

    double s_t = 0, s_h = 0, s_k = 0, s_d = 0, mn = 1e300, mx = 0;
    for (int r = 0; r < p.runs; r++) {
        executar_cuda(p, d, himg, hcr, hci, st, ev, &t, NULL);
        s_t += t.total; s_h += t.h2d; s_k += t.kern; s_d += t.d2h;
        if (t.total < mn) mn = t.total;
        if (t.total > mx) mx = t.total;
        if (p.streams <= 1) printf("  execucao %d/%d: total=%.4f s (H2D=%.4f kernel=%.4f D2H=%.4f)\n", r + 1, p.runs, t.total, t.h2d, t.kern, t.d2h);
        else printf("  execucao %d/%d: total=%.4f s\n", r + 1, p.runs, t.total);
    }
    const double t_med = s_t / p.runs, h2d = s_h / p.runs, kern = s_k / p.runs, d2h = s_d / p.runs;

    // metricas: execucao extra instrumentada, depois restaura a imagem da configuracao original
    Metr met = nometr;
    if (p.fbc) {
        met = medir_fbc(p, d, himg, hcr, hci, st, ev, nsm);
        executar_cuda(p, d, himg, hcr, hci, st, ev, &t, NULL);
    }

    double t_esc = 0.0;
    if (p.salvar) {
        char fn[256]; double a = agora();
        snprintf(fn, sizeof(fn), "saida/%s_cuda_%s.ppm", p.cenario, p.kernel == K_PIXEL ? "pixel" : "persist");
        salvar_ppm(fn, himg, w, h, p.max_iter);
        salvar_binario("saida/mandelbrot_cuda.bin", himg, w, h);
        t_esc = agora() - a;
        printf("Escrita em disco: %.3f s\n", t_esc);
    }

    // baseline serial e corretude (referencia sempre sem simetria nem atalho)
    double t_seq = -1.0;
    Comparacao cmp = {0, 0, 0, 0, 0};
    int tem_cmp = 0;
    if (p.seq_runs > 0 || p.comparar) {
        int *ref = (int *)malloc(bytes_img);
        int n_ref = p.seq_runs > 0 ? p.seq_runs : 1;
        double soma = 0;
        for (int r = 0; r < n_ref; r++) {
            double a = agora();
            serial_host(p, hcr, hci, ref, 0);
            soma += agora() - a;
        }
        if (p.seq_runs > 0) t_seq = soma / n_ref;
        if (p.comparar) { cmp = comparar_matrizes(himg, ref, w, h); tem_cmp = 1; }
        free(ref);
    }

    double sp = -1, ef_sm = -1, ef_nuc = -1;
    if (t_seq > 0 && t_med > 0) { sp = t_seq / t_med; ef_sm = sp / nsm; ef_nuc = sp / ((double)nsm * cores_sm); }

    salvar_csv(p, gpu, t_med, mn, mx, t_seq, sp, ef_sm, ef_nuc, h2d, kern, d2h, t_alloc, t_esc, met, &cmp, tem_cmp);

    printf("T_medio=%.4f s | min=%.4f max=%.4f | %.3f Gpix/s | T_Alloc=%.3f s", t_med, mn, mx, (double)w * h / t_med / 1e9, t_alloc);
    if (p.streams <= 1) printf(" | H2D=%.4f kernel=%.4f D2H=%.4f (D2H = %.1f%% do total)", h2d, kern, d2h, 100.0 * d2h / t_med);
    if (sp > 0) printf("\nSpeedup=%.2f | Efic(SM)=%.4f | Efic(nucleos)=%.5f", sp, ef_sm, ef_nuc);
    printf("\nResultados em '%s'\n", p.csv);

    for (int e = 0; e < 4; e++) cudaEventDestroy(ev[e]);
    for (int s = 0; s < p.streams; s++) cudaStreamDestroy(st[s]);
    cudaFree(d.cr); cudaFree(d.ci); cudaFree(d.img); cudaFree(d.cnt);
    if (p.pageable) free(himg); else cudaFreeHost(himg);
    free(hcr); free(hci);
    return 0;
}
