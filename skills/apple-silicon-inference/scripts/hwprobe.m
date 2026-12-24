// hwprobe: measure what bounds local inference on this Mac. Prints one JSON object.
//   GPU: Metal families, working-set limit, read bandwidth   CPU: read bandwidth   SSD: uncached reads
// Build: clang -O3 -fobjc-arc -framework Foundation -framework Metal -o hwprobe hwprobe.m
// Usage: hwprobe [file]     file = a large existing file on the model's volume (read only). Without it, SSD is skipped.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

static double now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static uint64_t sysctl_u64(const char *name) {
    uint64_t v = 0; size_t n = sizeof(v);
    return sysctlbyname(name, &v, &n, NULL, 0) == 0 ? v : 0;
}

// ---- GPU: every thread sums 4 KiB, so writes are 1/1024 of the traffic
static NSString *const kSrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void rd(device const uint4 *a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
    "  uint4 s = 0; device const uint4 *p = a + (ulong)i*256; for (uint k = 0; k < 256; ++k) s += p[k];\n"
    "  o[i] = s.x ^ s.y ^ s.z ^ s.w; }\n";

static double gpu_bw(id<MTLDevice> dev, size_t bytes) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
    if (!lib) { return 0; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
    id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> o = [dev newBufferWithLength:bytes / 1024 options:MTLResourceStorageModeShared];
    if (!pso || !a || !o) { return 0; }
    memset(a.contents, 1, bytes);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    double best = 0;
    for (int rep = 0; rep < 8; rep++) {  // the first runs also ramp the GPU clock
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:a offset:0 atIndex:0];
        [e setBuffer:o offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(bytes / 4096, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth * 4, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { return 0; }
        best = MAX(best, bytes / (cb.GPUEndTime - cb.GPUStartTime) / 1e9);
    }
    return best;
}

// ---- CPU
typedef struct { const uint64_t *p; size_t n; uint64_t sum; } mem_arg;
static void *mem_worker(void *v) {
    mem_arg *a = v; uint64_t s[8] = {0};
    for (size_t i = 0; i + 8 <= a->n; i += 8) { for (int k = 0; k < 8; k++) { s[k] += a->p[i + k]; } }
    for (int k = 0; k < 8; k++) { a->sum += s[k]; }
    return NULL;
}
static double cpu_bw(int nt, const uint64_t *buf, size_t bytes) {
    pthread_t th[64]; mem_arg arg[64]; double best = 0; size_t per = bytes / 8 / nt;
    for (int rep = 0; rep < 4; rep++) {
        double t = now();
        for (int i = 0; i < nt; i++) { arg[i] = (mem_arg){buf + i * per, per, 0}; pthread_create(&th[i], NULL, mem_worker, &arg[i]); }
        for (int i = 0; i < nt; i++) { pthread_join(th[i], NULL); }
        best = MAX(best, bytes / (now() - t) / 1e9);
    }
    return best;
}

// ---- SSD
typedef struct { int fd; size_t blk; off_t blocks; uint64_t seed; int n; double bytes; } io_arg;
static void *io_worker(void *v) {
    io_arg *a = v; void *b = NULL; uint64_t x = a->seed;
    if (posix_memalign(&b, 16384, a->blk)) { return NULL; }
    for (int i = 0; i < a->n; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        ssize_t r = pread(a->fd, b, a->blk, (off_t)(x % (uint64_t)a->blocks) * (off_t)a->blk);
        if (r > 0) { a->bytes += r; }
    }
    free(b);
    return NULL;
}
static double ssd_rand(int fd, off_t size, size_t blk, int nt, size_t total, double *us) {
    pthread_t th[64]; io_arg arg[64]; int per = MAX(8, (int)(total / blk / nt)); double bytes = 0, t = now();
    for (int i = 0; i < nt; i++) {
        arg[i] = (io_arg){fd, blk, size / (off_t)blk, (0x9E3779B97F4A7C15ull * (i + 1)) ^ clock_gettime_nsec_np(CLOCK_REALTIME), per, 0};
        pthread_create(&th[i], NULL, io_worker, &arg[i]);
    }
    for (int i = 0; i < nt; i++) { pthread_join(th[i], NULL); bytes += arg[i].bytes; }
    double dt = now() - t;
    if (us) { *us = dt * 1e6 / per; }
    return bytes / dt / 1e9;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSMutableDictionary *out = [NSMutableDictionary dictionary];
        size_t ram = sysctl_u64("hw.memsize");
        size_t bytes = MIN((size_t)1 << 30, ram / 16) & ~(size_t)0xFFFFF;  // small enough not to push a busy 8-16 GB Mac into swap

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            int fam = 0;
            for (int f = 1; f <= 20; f++) { if ([dev supportsFamily:(MTLGPUFamily)(1000 + f)]) { fam = f; } }
            out[@"gpu_name"] = dev.name;
            out[@"gpu_apple_family"] = @(fam);
            out[@"gpu_metal3"] = @([dev supportsFamily:(MTLGPUFamily)5001]);
            out[@"gpu_metal4"] = @([dev supportsFamily:(MTLGPUFamily)5002]);
            out[@"gpu_working_set_mib"] = @(dev.recommendedMaxWorkingSetSize >> 20);
            out[@"gpu_max_buffer_mib"] = @(dev.maxBufferLength >> 20);
            out[@"gpu_read_gbs"] = @(round(gpu_bw(dev, bytes) * 10) / 10);
        }
        int pcores = (int)sysctl_u64("hw.perflevel0.physicalcpu"), all = (int)sysctl_u64("hw.physicalcpu");
        uint64_t *buf = malloc(bytes);
        memset(buf, 1, bytes);
        out[@"cpu_read_gbs_pcores"] = @(round(cpu_bw(MAX(1, MIN(pcores, 64)), buf, bytes) * 10) / 10);
        out[@"cpu_read_gbs_all"] = @(round(cpu_bw(MAX(1, MIN(all, 64)), buf, bytes) * 10) / 10);
        free(buf);

        if (argc > 1) {
            struct stat st;
            int fd = open(argv[1], O_RDONLY);
            if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > ((off_t)256 << 20)) {
                fcntl(fd, F_NOCACHE, 1);
                fcntl(fd, F_RDAHEAD, 0);
                double us = 0;
                out[@"ssd_1m_qd8_gbs"] = @(round(ssd_rand(fd, st.st_size, 1 << 20, 8, (size_t)1 << 30, NULL) * 100) / 100);
                out[@"ssd_256k_qd8_gbs"] = @(round(ssd_rand(fd, st.st_size, 1 << 18, 8, (size_t)512 << 20, NULL) * 100) / 100);
                out[@"ssd_16k_qd1_gbs"] = @(round(ssd_rand(fd, st.st_size, 1 << 14, 1, (size_t)32 << 20, &us) * 1000) / 1000);
                out[@"ssd_16k_qd1_us"] = @(round(us));
            } else { out[@"ssd_error"] = @"file missing or smaller than 256 MiB"; }
            if (fd >= 0) { close(fd); }
        }
        NSData *j = [NSJSONSerialization dataWithJSONObject:out options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nil];
        printf("%s\n", [[NSString alloc] initWithData:j encoding:NSUTF8StringEncoding].UTF8String);
    }
    return 0;
}
