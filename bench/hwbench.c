// hwbench: measure the hardware ceilings that bound LLM decode on this Mac.
//  1. CPU memory read bandwidth (multi-threaded streaming sum)
//  2. SSD sequential read (F_NOCACHE, large blocks, parallel)
//  3. SSD random small reads (F_NOCACHE, engram-row sized, QD via threads)
// Build: clang -O3 -march=native -o hwbench hwbench.c -lpthread
// Usage: ./hwbench <scratch_file_path> [file_gb]
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ---------- memory bandwidth ----------
typedef struct { const uint64_t *p; size_t n; uint64_t sum; } mem_arg;
static void *mem_worker(void *a_) {
  mem_arg *a = a_;
  uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (size_t i = 0; i + 4 <= a->n; i += 4) {
    s0 += a->p[i]; s1 += a->p[i + 1]; s2 += a->p[i + 2]; s3 += a->p[i + 3];
  }
  a->sum = s0 + s1 + s2 + s3;
  return NULL;
}
static double mem_bw(int threads, size_t bytes) {
  uint64_t *buf = malloc(bytes);
  memset(buf, 1, bytes);
  size_t n = bytes / 8, per = n / threads;
  pthread_t th[32];
  mem_arg args[32];
  double best = 0;
  for (int rep = 0; rep < 5; rep++) {
    double t = now();
    for (int i = 0; i < threads; i++) {
      args[i] = (mem_arg){buf + i * per, per, 0};
      pthread_create(&th[i], NULL, mem_worker, &args[i]);
    }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    double gbs = bytes / (now() - t) / 1e9;
    if (gbs > best) best = gbs;
  }
  free(buf);
  return best;
}

// ---------- SSD ----------
typedef struct { int fd; off_t start, len; size_t blk; uint64_t seed; int nrand; double bytes; } io_arg;
static void *seq_worker(void *a_) {
  io_arg *a = a_;
  char *b; posix_memalign((void **)&b, 16384, a->blk);
  for (off_t o = a->start; o < a->start + a->len; o += a->blk) {
    ssize_t r = pread(a->fd, b, a->blk, o);
    if (r <= 0) break;
    a->bytes += r;
  }
  free(b);
  return NULL;
}
static void *rand_worker(void *a_) {
  io_arg *a = a_;
  char *b; posix_memalign((void **)&b, 16384, a->blk);
  uint64_t x = a->seed;
  for (int i = 0; i < a->nrand; i++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    off_t o = (off_t)(x % (uint64_t)(a->len / a->blk)) * a->blk;
    ssize_t r = pread(a->fd, b, a->blk, o);
    if (r > 0) a->bytes += r;
  }
  free(b);
  return NULL;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <scratch_file> [file_gb]\n", argv[0]); return 1; }
  const char *path = argv[1];
  double gb = argc > 2 ? atof(argv[2]) : 8.0;
  off_t fsize = (off_t)(gb * (1 << 30));

  printf("== memory read bandwidth (2 GiB buffer) ==\n");
  int tc[] = {1, 4, 8};
  for (int i = 0; i < 3; i++) printf("  %d threads: %6.1f GB/s\n", tc[i], mem_bw(tc[i], (size_t)2 << 30));

  struct stat st;
  if (stat(path, &st) != 0 || st.st_size < fsize) {
    printf("== writing %.1f GiB test file ==\n", gb);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    fcntl(fd, F_NOCACHE, 1);
    size_t blk = 64 << 20;
    char *b = malloc(blk);
    for (size_t i = 0; i < blk; i++) b[i] = (char)(i * 2654435761u >> 24);
    for (off_t o = 0; o < fsize; o += blk) write(fd, b, blk);
    fsync(fd); close(fd); free(b);
  }

  int fd = open(path, O_RDONLY);
  fcntl(fd, F_NOCACHE, 1);
  fcntl(fd, F_RDAHEAD, 0);

  printf("== SSD sequential read, F_NOCACHE ==\n");
  int qds[] = {1, 4, 8};
  for (int q = 0; q < 3; q++) {
    pthread_t th[16]; io_arg a[16];
    off_t per = fsize / qds[q];
    double t = now();
    for (int i = 0; i < qds[q]; i++) {
      a[i] = (io_arg){fd, i * per, per, 8 << 20, 0, 0, 0};
      pthread_create(&th[i], NULL, seq_worker, &a[i]);
    }
    double tot = 0;
    for (int i = 0; i < qds[q]; i++) { pthread_join(th[i], NULL); tot += a[i].bytes; }
    printf("  8 MiB blocks, %d threads: %6.2f GB/s\n", qds[q], tot / (now() - t) / 1e9);
  }

  printf("== SSD random read, F_NOCACHE ==\n");
  size_t blks[] = {16384, 262144, 1 << 20};
  int qd2[] = {1, 8, 32};
  for (int b = 0; b < 3; b++)
    for (int q = 0; q < 3; q++) {
      pthread_t th[64]; io_arg a[64];
      int nper = (int)((512ull << 20) / blks[b] / qd2[q]);
      if (nper < 16) nper = 16;
      double t = now();
      for (int i = 0; i < qd2[q]; i++) {
        a[i] = (io_arg){fd, 0, fsize, blks[b], 0x9E3779B97F4A7C15ull * (i + 1 + b * 100), nper, 0};
        pthread_create(&th[i], NULL, rand_worker, &a[i]);
      }
      double tot = 0;
      for (int i = 0; i < qd2[q]; i++) { pthread_join(th[i], NULL); tot += a[i].bytes; }
      double dt = now() - t;
      printf("  %7zu B, QD%-2d: %6.2f GB/s  %8.0f IOPS  %6.1f us/op\n", blks[b], qd2[q],
             tot / dt / 1e9, tot / blks[b] / dt, dt * 1e6 * qd2[q] / (tot / blks[b]));
    }
  close(fd);
  return 0;
}
