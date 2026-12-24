// ktune - tune llama.cpp's Metal matrix-vector kernels for the Mac it runs on.
//
// Decode time is mostly matrix x vector. llama.cpp fixes two shape numbers per
// quant type for every Apple GPU, in ggml-metal-impl.h:
//   N_R0_<TYPE>  rows handled by one SIMD group
//   N_SG_<TYPE>  SIMD groups in one threadgroup
// ktune compiles the real shader source with other values, times each one on
// this GPU with weights read from DRAM, compares the output with the stock
// kernel, and prints the values that win. No model file and no llama.cpp build
// are needed, only a source checkout.
//
// Build: clang -O2 -fobjc-arc -framework Foundation -framework Metal ktune.m -o ktune
// Run:   ./ktune /path/to/llama.cpp [--types q4_K,q8_0] [--shapes 896x4864,...]
//                [--rounds 40] [--mb 24] [--alt /path/to/other/llama.cpp]
//                [--extra kernels.metal] [--hot 1] [--json out.json]
// --draft 2,3,4  tune the few-row path instead: the target model checks 1 + N drafted
//          tokens at once, so N drafted tokens means N + 1 rows. Compares llama.cpp's
//          choice (its thresholds come from an M3 Ultra) with every other path.
// --alt    also time the kernels of another checkout (a fork), without building it
// --extra  also time kernels named kernel_mul_mv_<type>_f32_<tag>_r<rows>
// --hot 1  reread one small matrix from the GPU caches. This removes DRAM and shows
//          the compute limit, which is what caps chips with more bandwidth per core
//          (M1/M2 Pro, Max, Ultra).
// Many short timings in alternating order; the fast fifth of each is compared,
// because other programs can only add time. The stock kernel is timed twice: if
// the two copies disagree the line is marked NOISY and no winner is named.
// [a-b] is the lowest and highest speedup over four separate blocks of rounds.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct { const char *name, *macro; int bk, bytes, h0, h1, smemPerRow, smemFixed, perSg; } QT;
// bk: weights per block, bytes: block size, h0/h1: byte offsets of the half scales
// perSg: 1 if every SIMD group owns nr0 rows, 0 if the threadgroup shares them
static const QT TYPES[] = {
    {"q4_0",   "Q4_0",   32,  18,   0,  -1, 0,   0,   1},
    {"q4_1",   "Q4_1",   32,  20,   0,   2, 0,   0,   1},
    {"q5_0",   "Q5_0",   32,  22,   0,  -1, 0,   0,   1},
    {"q8_0",   "Q8_0",   32,  34,   0,  -1, 128, 0,   0},
    {"q2_K",   "Q2_K",   256, 84,  80,  82, 0,   0,   1},
    {"q3_K",   "Q3_K",   256, 110, 108, -1, 0,   0,   1},
    {"q4_K",   "Q4_K",   256, 144,  0,   2, 0,   0,   1},
    {"q5_K",   "Q5_K",   256, 176,  0,   2, 0,   0,   1},
    {"q6_K",   "Q6_K",   256, 210, 208, -1, 0,   0,   1},
    {"iq4_nl", "IQ4_NL", 32,  18,   0,  -1, 0,   128, 1},
    {"iq4_xs", "IQ4_XS", 256, 136,  0,  -1, 0,   128, 1},
};
enum { NTYPES = sizeof(TYPES)/sizeof(TYPES[0]) };

// must match ggml_metal_kargs_mul_mv; checked against the checkout at startup
typedef struct {
    int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
    int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
    int32_t ne0, ne1, nr0; int16_t r2, r3;
} Args;
static NSString *const ARGS_FIELDS =
    @"int32_tne00;int32_tne01;int32_tne02;uint64_tnb00;uint64_tnb01;uint64_tnb02;uint64_tnb03;"
    @"int32_tne10;int32_tne11;int32_tne12;uint64_tnb10;uint64_tnb11;uint64_tnb12;uint64_tnb13;"
    @"int32_tne0;int32_tne1;int32_tnr0;int16_tr2;int16_tr3;";

static void die(NSString *m) { fprintf(stderr, "ktune: %s\n", m.UTF8String); exit(1); }

static NSString *slurp(NSString *p) {
    NSString *s = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:nil];
    if (!s) die([@"cannot read " stringByAppendingString:p]);
    return s;
}

static NSString *sub(NSString *s, NSString *re, NSString *with) {
    NSRegularExpression *r = [NSRegularExpression regularExpressionWithPattern:re
        options:NSRegularExpressionAnchorsMatchLines error:nil];
    return [r stringByReplacingMatchesInString:s options:0 range:NSMakeRange(0, s.length) withTemplate:with];
}

static int macro(NSString *impl, NSString *name) {
    NSRegularExpression *r = [NSRegularExpression regularExpressionWithPattern:
        [NSString stringWithFormat:@"^#define %@[ \\t]+(\\d+)", name]
        options:NSRegularExpressionAnchorsMatchLines error:nil];
    NSTextCheckingResult *m = [r firstMatchInString:impl options:0 range:NSMakeRange(0, impl.length)];
    return m ? [[impl substringWithRange:[m rangeAtIndex:1]] intValue] : -1;
}

static NSString *implOf(NSString *root) {
    return slurp([root stringByAppendingPathComponent:@"ggml/src/ggml-metal/ggml-metal-impl.h"]);
}

static void checkArgs(NSString *root) {
    NSString *s = implOf(root);
    NSRange e = [s rangeOfString:@"} ggml_metal_kargs_mul_mv;"];
    if (e.location == NSNotFound) die([root stringByAppendingString:@": ggml_metal_kargs_mul_mv not found"]);
    NSRange b = [s rangeOfString:@"typedef struct {" options:NSBackwardsSearch range:NSMakeRange(0, e.location)];
    NSString *body = [s substringWithRange:NSMakeRange(NSMaxRange(b), e.location - NSMaxRange(b))];
    body = sub(sub(body, @"//.*$", @""), @"\\s+", @"");
    if (![body isEqualToString:ARGS_FIELDS])
        die([root stringByAppendingString:@": argument layout differs from the one ktune knows; update Args"]);
}

// one shader source with nr0 forced to `rows` for every type (rows = 0: stock)
static NSString *source(NSString *root, NSString *file, int rows) {
    NSString *mdir = [root stringByAppendingPathComponent:@"ggml/src/ggml-metal"];
    NSString *k = [mdir stringByAppendingPathComponent:@"kernels"], *impl = implOf(root);
    if (rows) for (int i = 0; i < NTYPES; i++)
        impl = sub(impl, [NSString stringWithFormat:@"^#define N_R0_%s[ \\t]+\\d+", TYPES[i].macro],
                   [NSString stringWithFormat:@"#define N_R0_%s %d", TYPES[i].macro, rows]);
    NSMutableString *o = [NSMutableString string];
    for (NSString *f in @[@"common.h", @"dequantize.h", file])
        [o appendFormat:@"%@\n", slurp([k stringByAppendingPathComponent:f])];
    // the MUL_MAT_ID instantiations are not timed here and clash when N_R0_X equals N_R0_ID_X
    NSString *s = sub(o, @"^template \\[\\[host_name\\(\"kernel_mul_mv_id_[^\n]*;[ \\t]*$", @"");
    s = sub(s, @"^#include \"(common|dequantize)\\.h\"$|^#pragma once$", @"");
    s = [s stringByReplacingOccurrencesOfString:@"__embed_ggml-common.h__"
            withString:slurp([root stringByAppendingPathComponent:@"ggml/src/ggml-common.h"])];
    return [s stringByReplacingOccurrencesOfString:@"#include \"ggml-metal-impl.h\"" withString:impl];
}

// random weights with sane scales
static void fillWeights(id<MTLBuffer> W, size_t pool, const QT *t) {
    uint32_t *w = W.contents, s = 7; for (size_t i = 0; i < pool/4; i++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; w[i] = s; }
    for (size_t o = 0; o + t->bytes <= pool; o += t->bytes) {
        __fp16 d = 0.01f + (o / t->bytes % 7) * 0.001f;
        memcpy((char*)W.contents + o + t->h0, &d, 2); if (t->h1 >= 0) memcpy((char*)W.contents + o + t->h1, &d, 2);
    }
}

enum { MAXR = 200 };
static int cmpd(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
// Time of an undisturbed run: other programs only ever add time, so take the fast end of many short timings.
static double fast(const double *t, int n) { double v[MAXR]; memcpy(v, t, n * sizeof *v); qsort(v, n, sizeof *v, cmpd); return v[n / 5]; }
// Speedup of b over a from all rounds, and the lowest and highest value over four separate blocks of rounds.
enum { BLOCKS = 4 };
static double speedup(const double *a, const double *b, int n, double *lo, double *hi) {
    *lo = 1e9; *hi = 0; int m = n / BLOCKS;
    for (int k = 0; k < BLOCKS; k++) { double x = fast(a + k * m, m) / fast(b + k * m, m); *lo = MIN(*lo, x); *hi = MAX(*hi, x); }
    return fast(a, n) / fast(b, n);
}

typedef struct { int kind, nr, sg; double gbs, ratio, lo, hi, err; char tag[16]; } Var;
enum { STOCK, CONTROL, SHAPE, ALT, EXTRA, MAXV = 48 };

// GPU load in percent from the driver, -1 if unknown
static int gpuBusy(void) {
    int best = 101;
    for (int i = 0; i < 4; i++) {
        FILE *f = popen("/usr/sbin/ioreg -r -d 1 -c IOAccelerator", "r"); if (!f) return -1;
        char l[8192]; int v = -1; while (fgets(l, sizeof l, f)) { char *p = strstr(l, "\"Device Utilization %\"="); if (p) v = atoi(p + 23); }
        pclose(f); if (v < 0) return -1; if (v < best) best = v; usleep(150000);
    }
    return best;
}

// --- few-row path -----------------------------------------------------------

// must match ggml_metal_kargs_mul_mv_ext
typedef struct {
    int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
    int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
    int32_t ne0, ne1; int16_t r2, r3;
} ArgsExt;

// llama.cpp's own threshold for a type, read from ggml_metal_mul_mv_mma_rows_min in the checkout
static int stockRowsMin(NSString *root, const char *macroName) {
    NSString *s = slurp([root stringByAppendingPathComponent:@"ggml/src/ggml-metal/ggml-metal-common.cpp"]);
    NSRange b = [s rangeOfString:@"ggml_metal_mul_mv_mma_rows_min("];
    if (b.location == NSNotFound) die(@"few-row threshold function not found in this checkout");
    bool hit = false, dflt = false;
    for (NSString *l in [[s substringFromIndex:b.location] componentsSeparatedByString:@"\n"]) {
        if ([l containsString:[NSString stringWithFormat:@"case GGML_TYPE_%s:", macroName]]) hit = true;
        if ([l containsString:@"default:"]) dflt = true;
        NSRange r = [l rangeOfString:@"return "];
        if (r.location != NSNotFound) { if (hit || dflt) return [[l substringFromIndex:NSMaxRange(r)] intValue]; }
    }
    die(@"could not read the few-row threshold"); return 0;
}

typedef struct { bool mma; int nsg, nt; double ratio, lo, hi, err, us; } Path;

static int runDraft(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *root, NSString *types, NSString *shapes, NSString *ns, int rounds, size_t mb, int busy, NSString *json) {
    NSString *f[] = {@"mul_mv.metal", @"mul_mv_mma.metal"}; __strong id<MTLLibrary> lib[2];
    for (int i = 0; i < 2; i++) {
        MTLCompileOptions *o = [MTLCompileOptions new]; NSError *e = nil; o.preprocessorMacros = @{@"GGML_METAL_EMBED_LIBRARY": @"1", @"GGML_METAL_HAS_BF16": @"1"};
        lib[i] = [dev newLibraryWithSource:source(root, f[i], 0) options:o error:&e]; if (!lib[i]) die(e.localizedDescription);
    }
    NSString *impl = implOf(root); size_t pool = 256 << 20; NSMutableArray *out = [NSMutableArray array];
    id<MTLBuffer> W = [dev newBufferWithLength:pool options:0], X = [dev newBufferWithLength:4 << 20 options:0], Y = [dev newBufferWithLength:16 << 20 options:0];
    srandom(1); for (size_t i = 0; i < (1 << 20); i++) ((float*)X.contents)[i] = (random() % 2001 - 1000) / 1000.f;
    for (NSString *tn in [types componentsSeparatedByString:@","]) {
        const QT *t = NULL; for (int i = 0; i < NTYPES; i++) if (!strcasecmp(TYPES[i].name, tn.UTF8String)) t = &TYPES[i];
        if (!t) die([@"unknown type " stringByAppendingString:tn]);
        int sr = macro(impl, [NSString stringWithFormat:@"N_R0_%s", t->macro]), ss = macro(impl, [NSString stringWithFormat:@"N_SG_%s", t->macro]), rmin = stockRowsMin(root, t->macro);
        fillWeights(W, pool, t);
        for (NSString *sh in [shapes componentsSeparatedByString:@","]) {
            NSArray *cr = [sh componentsSeparatedByString:@"x"]; int C = [cr[0] intValue], Rw = [cr[1] intValue]; if (C % t->bk) continue;
            size_t rowB = (size_t)C / t->bk * t->bytes, mat = rowB * Rw; if (mat > pool / 2) continue;
            int nMat = MIN(512, MAX(1, (int)((mb << 20) / mat))), slots = (int)(pool / mat);
            double t1 = 0;
            for (NSString *n_ in [[@"1," stringByAppendingString:ns] componentsSeparatedByString:@","]) {
                int n = n_.intValue; if (n < 1 || n > 8) die(@"--draft takes row counts from 2 to 8");
                // stock tiling, from ggml_metal_op_mul_mat_mma_tiling
                int sg = Rw <= 64 ? 32 : Rw <= 6144 ? 16 : 8, nt = 4; while (nt > 1 && nt > Rw / 1024) nt /= 2;
                Path v[16]; int nv = 0; Path mv = {false, ss, 0}, mm = {true, sg, nt}; bool useMma = n >= rmin && n > 1;
                v[nv++] = useMma ? mm : mv; v[nv++] = useMma ? mm : mv;                       // stock choice, twice
                if (n > 1) { v[nv++] = useMma ? mv : mm; for (int g = 8; g <= 16; g *= 2) for (int k = 1; k <= 4; k *= 2) if (!(g == sg && k == nt)) v[nv++] = (Path){true, g, k}; }
                __strong id<MTLComputePipelineState> pso[16]; static double tm[16][MAXR]; float *ref = NULL;
                for (int i = 0; i < nv; i++) {
                    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new]; int16_t g = v[i].nsg, one = 1; bool no = false; int32_t ne00 = C; int b = v[i].mma ? 2300 : 600;
                    if (v[i].mma) { [cv setConstantValue:&g type:MTLDataTypeShort atIndex:b]; for (int k = 1; k <= 3; k++) [cv setConstantValue:&one type:MTLDataTypeShort atIndex:b + k];
                        [cv setConstantValue:&ne00 type:MTLDataTypeInt atIndex:b + 4]; [cv setConstantValue:&no type:MTLDataTypeBool atIndex:b + 5]; }
                    else { [cv setConstantValue:&g type:MTLDataTypeShort atIndex:b]; for (int k = 2; k <= 4; k++) [cv setConstantValue:&one type:MTLDataTypeShort atIndex:b + k]; [cv setConstantValue:&no type:MTLDataTypeBool atIndex:b + 5]; }
                    NSString *kn = v[i].mma ? [NSString stringWithFormat:@"kernel_mul_mv_mma_%s_f32_nt%d_rt1", t->name, v[i].nt] : [NSString stringWithFormat:@"kernel_mul_mv_%s_f32", t->name];
                    NSError *e = nil; id<MTLFunction> fn = [lib[v[i].mma] newFunctionWithName:kn constantValues:cv error:&e]; pso[i] = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
                    if (!pso[i]) die([NSString stringWithFormat:@"%@: %@", kn, e.localizedDescription]);
                    // Metal silently runs nothing above this limit. llama.cpp halves the SIMD groups; do that for its own choice, drop the rest.
                    if ((int)pso[i].maxTotalThreadsPerThreadgroup < 32 * v[i].nsg) {
                        if (i < 2) { v[i].nsg /= 2; i--; } else { v[i] = v[--nv]; i--; }
                    }
                }
                Args a = {C, Rw, 1, t->bytes, rowB, mat, mat, C, n, 1, 4, 4ull*C, 4ull*C*n, 4ull*C*n, Rw, n, sr, 1, 1};
                ArgsExt x = {C, Rw, 1, t->bytes, rowB, mat, mat, C, n, 1, 4, 4ull*C, 4ull*C*n, 4ull*C*n, Rw, n, 1, 1};
                for (int r = -1; r < rounds; r++) for (int j = 0; j < nv; j++) { @autoreleasepool {
                    int i = r & 1 ? nv - 1 - j : j; if (r < 0) i = j;
                    id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder]; [en setComputePipelineState:pso[i]];
                    if (v[i].mma) [en setBytes:&x length:sizeof x atIndex:0]; else [en setBytes:&a length:sizeof a atIndex:0];
                    [en setBuffer:X offset:0 atIndex:2]; [en setBuffer:Y offset:0 atIndex:3]; [en setBuffer:Y offset:0 atIndex:4];
                    int sm = v[i].mma ? v[i].nsg * v[i].nt * 256 : t->smemPerRow * sr + t->smemFixed; if (sm) [en setThreadgroupMemoryLength:sm atIndex:0];
                    int own = v[i].mma ? 8 * v[i].nt : t->perSg ? sr * ss : sr, m1 = r < 0 ? 1 : nMat;
                    for (int m = 0; m < m1; m++) { [en setBuffer:W offset:mat * (size_t)((m + (r < 0 ? 0 : (r * nv + j) * nMat)) % slots) atIndex:1];
                        [en dispatchThreadgroups:MTLSizeMake((Rw + own - 1) / own, v[i].mma ? 1 : n, 1) threadsPerThreadgroup:MTLSizeMake(32 * v[i].nsg, 1, 1)]; }
                    [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) die(cb.error.localizedDescription);
                    if (r >= 0) { tm[i][r] = cb.GPUEndTime - cb.GPUStartTime; continue; }
                    const float *y = Y.contents; size_t N = (size_t)Rw * n;
                    if (i == 0) { ref = malloc(4 * N); memcpy(ref, y, 4 * N); }
                    double num = 0, den = 0; for (size_t k = 0; k < N; k++) { num += pow(y[k] - ref[k], 2); den += pow(ref[k], 2); } v[i].err = den > 0 ? sqrt(num / den) : 1;
                    memset(Y.contents, 0, 4 * N);
                } }
                for (int i = 0; i < nv; i++) { v[i].ratio = speedup(tm[0], tm[i], rounds, &v[i].lo, &v[i].hi); v[i].us = fast(tm[i], rounds) / nMat * 1e6; }
                free(ref); if (n == 1) { t1 = v[0].us; continue; }
                double noise = MAX(fabs(v[1].ratio - 1), (v[1].hi - v[1].lo) / 2); bool noisy = busy > 60 || noise > 0.05;
                int b = 0; for (int i = 2; i < nv; i++) if (v[i].err < 1e-5 && v[i].ratio > v[b].ratio) b = i;
                for (int i = 0; i < nv; i++) [out addObject:@{@"type": @(t->name), @"cols": @(C), @"rows": @(Rw), @"n": @(n), @"stock": @(i < 2), @"mma": @(v[i].mma), @"nsg": @(v[i].nsg), @"nt": @(v[i].nt),
                    @"us": @(v[i].us), @"cost_vs_1": @(v[i].us / t1), @"speedup": @(v[i].ratio), @"q1": @(v[i].lo), @"q3": @(v[i].hi), @"rel_err": @(v[i].err), @"noise": @(noise), @"noisy": @(noisy)}];
                char d[2][32]; for (int k = 0; k < 2; k++) { Path *p = &v[k ? b : 0]; if (p->mma) snprintf(d[k], 32, "mma %dx%d", p->nsg, p->nt); else strcpy(d[k], "mat-vec"); }
                printf("%-6s %4dx%-6d n=%d costs %.2fx of n=1 +-%.0f%% | stock %-8s | best %-8s %.2fx [%.2f-%.2f]%s\n", t->name, C, Rw, n, v[0].us / t1, noise * 100, d[0], d[1], v[b].ratio, v[b].lo, v[b].hi,
                    noisy ? " NOISY" : v[b].lo > 1 + MAX(noise, 0.02) ? " WIN" : ""); fflush(stdout);
            }
        }
    }
    if (json) [[NSJSONSerialization dataWithJSONObject:@{@"device": dev.name, @"results": out} options:NSJSONWritingPrettyPrinted error:nil] writeToFile:json atomically:YES];
    return 0;
}

int main(int argc, char **argv) { @autoreleasepool {
    if (argc < 2 || argv[1][0] == '-') die(@"usage: ktune LLAMA_CPP_DIR [--types a,b] [--shapes CxR,..] [--rounds N] [--mb N] [--alt DIR] [--draft 2,3,4] [--extra F] [--hot 1] [--json F]");
    NSString *root = @(argv[1]), *alt = nil, *json = nil, *extra = nil, *draft = nil, *types = @"q4_0,q4_K,q5_K,q6_K,q8_0,q2_K", *shapes = @"512x2048,1024x4096,2048x2048,2048x8192,4096x4096";
    int rounds = 40; size_t mb = 24; bool hot = false;
    for (int i = 2; i + 1 < argc; i += 2) {
        NSString *a = @(argv[i]), *v = @(argv[i+1]);
        if ([a isEqual:@"--types"]) types = v; else if ([a isEqual:@"--shapes"]) shapes = v;
        else if ([a isEqual:@"--rounds"]) rounds = MAX(20, v.intValue); else if ([a isEqual:@"--mb"]) mb = MAX(8, v.intValue);
        else if ([a isEqual:@"--alt"]) alt = v; else if ([a isEqual:@"--json"]) json = v; else if ([a isEqual:@"--extra"]) extra = v; else if ([a isEqual:@"--draft"]) draft = v; else if ([a isEqual:@"--hot"]) hot = v.intValue; else die([@"unknown option " stringByAppendingString:a]);
    }
    checkArgs(root); if (alt) checkArgs(alt);
    NSString *impl = implOf(root);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) die(@"no Metal device");
    id<MTLCommandQueue> q = [dev newCommandQueue];
    rounds = MIN(MAXR, (rounds + BLOCKS - 1) / BLOCKS * BLOCKS);
    int busy = gpuBusy();
    printf("# %s, %d rounds, %zu MB of weights per timing, %s\n", dev.name.UTF8String, rounds, mb, hot ? "from GPU caches (compute limit)" : "from DRAM");
    if (busy > 60) printf("# WARNING: another program is using the GPU (%d%% busy). Wait for it; these timings are not usable.\n", busy);

    if (draft) return runDraft(dev, q, root, types, shapes, draft, rounds, mb, busy, json);

    // compile: stock, forced rows 1/2/4/8, optional other checkout; in parallel
    static const int R[] = {0, 1, 2, 4, 8, 0}; const int NL = alt ? 6 : 5;
    __strong id<MTLLibrary> *libs = (__strong id<MTLLibrary> *)calloc(6, sizeof(id));
    dispatch_apply(NL, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        MTLCompileOptions *o = [MTLCompileOptions new]; NSError *e = nil;
        NSMutableDictionary *p = [@{@"GGML_METAL_EMBED_LIBRARY": @"1"} mutableCopy];
        if ([dev supportsFamily:MTLGPUFamilyMetal3] && [dev supportsFamily:MTLGPUFamilyApple6]) p[@"GGML_METAL_HAS_BF16"] = @"1";
        o.preprocessorMacros = p;
        id<MTLLibrary> l = [dev newLibraryWithSource:(i == 0 && extra ? [source(root, @"mul_mv.metal", 0) stringByAppendingString:slurp(extra)] : source(i == 5 ? alt : root, @"mul_mv.metal", R[i])) options:o error:&e];
        if (!l) die([@"shader compile failed: " stringByAppendingString:e.localizedDescription]);
        libs[i] = l;
    });

    size_t pool = 256 << 20;                          // far above the caches, so weights come from DRAM
    id<MTLBuffer> W = [dev newBufferWithLength:pool options:MTLResourceStorageModeShared];
    id<MTLBuffer> X = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
    id<MTLBuffer> Y = [dev newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared];
    srandom(1); for (size_t i = 0; i < (1 << 18); i++) ((float*)X.contents)[i] = (random() % 2001 - 1000) / 1000.f;
    NSMutableArray *out = [NSMutableArray array];

    for (NSString *tn in [types componentsSeparatedByString:@","]) {
        const QT *t = NULL; for (int i = 0; i < NTYPES; i++) if (!strcasecmp(TYPES[i].name, tn.UTF8String)) t = &TYPES[i];
        if (!t) die([@"unknown type " stringByAppendingString:tn]);
        int sr = macro(impl, [NSString stringWithFormat:@"N_R0_%s", t->macro]), ss = macro(impl, [NSString stringWithFormat:@"N_SG_%s", t->macro]);
        if (sr < 1 || ss < 1) die([@"shape constants not found for " stringByAppendingString:tn]);
        fillWeights(W, pool, t);
        for (NSString *sh in [shapes componentsSeparatedByString:@","]) {
            NSArray *cr = [sh componentsSeparatedByString:@"x"]; int C = [cr[0] intValue], Rw = [cr[1] intValue];
            if (C % t->bk) continue;
            size_t rowB = (size_t)C / t->bk * t->bytes, mat = rowB * Rw;
            if (mat > pool / 2) { fprintf(stderr, "skip %s %s: too large, use fewer rows\n", t->name, sh.UTF8String); continue; }
            int nMat = (int)((mb << 20) / mat), slots = hot ? 1 : (int)(pool / mat); if (nMat < 1) nMat = 1; if (nMat > 1024) nMat = 1024;
            Var v[MAXV]; int nv = 0;
            v[nv++] = (Var){STOCK, sr, ss}; v[nv++] = (Var){CONTROL, sr, ss};
            if (alt) { NSString *ai = implOf(alt); v[nv++] = (Var){ALT, macro(ai, [NSString stringWithFormat:@"N_R0_%s", t->macro]), macro(ai, [NSString stringWithFormat:@"N_SG_%s", t->macro]), .tag = "alt"}; }
            for (int r = 1; r <= 8; r *= 2) for (int g = 1; g <= 8; g *= 2) if (!(r == sr && g == ss)) v[nv++] = (Var){SHAPE, r, g};
            NSString *kn = [NSString stringWithFormat:@"kernel_mul_mv_%s_f32", t->name], *pre = [kn stringByAppendingString:@"_"];
            if (extra) for (NSString *f in [libs[0].functionNames sortedArrayUsingSelector:@selector(compare:)]) {
                NSRange p = [f rangeOfString:@"_r" options:NSBackwardsSearch];
                if (![f hasPrefix:pre] || p.location == NSNotFound || p.location <= pre.length) continue;
                for (int g = 2; g <= 4 && nv < MAXV; g *= 2) { v[nv] = (Var){EXTRA, [[f substringFromIndex:NSMaxRange(p)] intValue], g};
                    strlcpy(v[nv++].tag, [f substringWithRange:NSMakeRange(pre.length, p.location - pre.length)].UTF8String, 16); }
            }
            __strong id<MTLComputePipelineState> pso[MAXV]; float *ref = NULL;
            static double tm[MAXV][MAXR];
            for (int i = 0; i < nv; i++) {
                MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new]; int16_t g = v[i].sg, one = 1; bool f = false;
                [cv setConstantValue:&g type:MTLDataTypeShort atIndex:600]; [cv setConstantValue:&one type:MTLDataTypeShort atIndex:602];
                [cv setConstantValue:&one type:MTLDataTypeShort atIndex:603]; [cv setConstantValue:&one type:MTLDataTypeShort atIndex:604];
                [cv setConstantValue:&f type:MTLDataTypeBool atIndex:605];
                int li = v[i].kind == ALT ? 5 : v[i].kind != SHAPE ? 0 : v[i].nr == 1 ? 1 : v[i].nr == 2 ? 2 : v[i].nr == 4 ? 3 : 4;
                NSError *e = nil; id<MTLFunction> fn = [libs[li] newFunctionWithName:v[i].kind == EXTRA ? [NSString stringWithFormat:@"%@%s_r%d", pre, v[i].tag, v[i].nr] : kn constantValues:cv error:&e];
                pso[i] = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
                if (!pso[i]) die([NSString stringWithFormat:@"%@: %@", kn, e.localizedDescription]);
                // Metal silently runs nothing above this limit
                if ((int)pso[i].maxTotalThreadsPerThreadgroup < 32 * v[i].sg) { if (i < 2) die(@"stock shape exceeds the thread limit"); v[i] = v[--nv]; i--; }
            }
            Args a = {C, Rw, 1, t->bytes, rowB, mat, mat, C, 1, 1, 4, 4ull*C, 4ull*C, 4ull*C, Rw, 1, 0, 1, 1};
            // round -1 checks the output, later rounds time; order alternates each round
            for (int r = -1; r < rounds; r++) for (int j = 0; j < nv; j++) { @autoreleasepool {
                int i = r & 1 ? nv - 1 - j : j; if (r < 0) i = j;
                int n = r < 0 ? 1 : nMat, own = t->perSg ? v[i].nr * v[i].sg : v[i].nr;
                a.nr0 = v[i].nr;
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                [en setComputePipelineState:pso[i]]; [en setBytes:&a length:sizeof a atIndex:0];
                [en setBuffer:X offset:0 atIndex:2]; [en setBuffer:Y offset:0 atIndex:3];
                int sm = t->smemPerRow * v[i].nr + t->smemFixed; if (sm) [en setThreadgroupMemoryLength:sm atIndex:0];
                for (int m = 0; m < n; m++) {
                    [en setBuffer:W offset:mat * (size_t)((m + (r < 0 ? 0 : (r * nv + j) * nMat)) % slots) atIndex:1];
                    [en dispatchThreadgroups:MTLSizeMake((Rw + own - 1) / own, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * v[i].sg, 1, 1)];
                }
                [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) die(cb.error.localizedDescription);
                if (r >= 0) { tm[i][r] = cb.GPUEndTime - cb.GPUStartTime; continue; }
                const float *y = Y.contents;
                if (v[i].kind == STOCK) { ref = malloc(4 * Rw); memcpy(ref, y, 4 * Rw); double z = 0; for (int k = 0; k < Rw; k++) z += fabs(ref[k]); if (!(z > 0) || !isfinite(z)) die(@"stock output is zero or not finite"); }
                else { double num = 0, den = 0; for (int k = 0; k < Rw; k++) { num += pow(y[k] - ref[k], 2); den += pow(ref[k], 2); } v[i].err = sqrt(num / den); }
                memset(Y.contents, 0, 4 * Rw);
            } }
            for (int i = 0; i < nv; i++) {
                v[i].ratio = speedup(tm[0], tm[i], rounds, &v[i].lo, &v[i].hi);
                v[i].gbs = mat * (double)nMat / fast(tm[i], rounds) / 1e9;
            }
            // noise: how far the second copy of the stock kernel lands from the first
            double noise = MAX(fabs(v[1].ratio - 1), (v[1].hi - v[1].lo) / 2); bool noisy = busy > 60 || noise > 0.05;
            const char *K[] = {"stock", "control", "shape", "alt", "extra"};
            for (int i = 0; i < nv; i++) [out addObject:@{@"type": @(t->name), @"cols": @(C), @"rows": @(Rw), @"kind": @(K[v[i].kind]), @"tag": @(v[i].tag), @"nr0": @(v[i].nr), @"nsg": @(v[i].sg),
                @"gbs": @(v[i].gbs), @"speedup": @(v[i].ratio), @"q1": @(v[i].lo), @"q3": @(v[i].hi), @"rel_err": @(v[i].err), @"noise": @(noise), @"noisy": @(noisy)}];
            printf("%-6s %4dx%-6d stock %dx%d %5.1f GB/s +-%.0f%%", t->name, C, Rw, sr, ss, v[0].gbs, noise * 100);
            for (int kind = SHAPE; kind <= EXTRA; kind++) {
                int b = -1; for (int i = 0; i < nv; i++) if (v[i].kind == kind && (kind == ALT || v[i].err < 1e-5) && (b < 0 || v[i].ratio > v[b].ratio)) b = i;
                if (b < 0) continue;
                char e[32]; if (v[b].err == 0) strcpy(e, "bit-exact"); else snprintf(e, sizeof e, "err %.0e", v[b].err);
                printf(" | %s %dx%d %.2fx [%.2f-%.2f] %s%s", kind == SHAPE ? "shape" : v[b].tag, v[b].nr, v[b].sg, v[b].ratio, v[b].lo, v[b].hi, e,
                    noisy ? "" : v[b].lo > 1 + MAX(noise, 0.02) ? " WIN" : "");
            }
            if (noisy) printf(" | NOISY");
            printf("\n"); fflush(stdout); free(ref);
        }
    }
    if (json) { NSData *d = [NSJSONSerialization dataWithJSONObject:@{@"device": dev.name, @"rounds": @(rounds), @"results": out} options:NSJSONWritingPrettyPrinted error:nil]; [d writeToFile:json atomically:YES]; }
    return 0;
} }
