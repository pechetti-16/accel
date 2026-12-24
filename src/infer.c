#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

#define IN 784
#define H 64
#define OUT 10
#define N 10000

static void *load(const char *path, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    void *p = malloc(bytes);
    if (fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "short read: %s\n", path); exit(1); }
    fclose(f);
    return p;
}

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void infer_one(const int8_t *x, const int8_t *w1, const int32_t *b1,
                      const int8_t *w2, const int32_t *b2, float m1, int32_t *out) {
    int8_t h[H];
    for (int j = 0; j < H; j++) {
        int32_t acc = b1[j];
        for (int i = 0; i < IN; i++) acc += (int32_t)x[i] * (int32_t)w1[j * IN + i];
        if (acc < 0) acc = 0;
        float v = nearbyintf((float)acc * m1);
        if (v > 127.0f) v = 127.0f;
        h[j] = (int8_t)v;
    }
    for (int k = 0; k < OUT; k++) {
        int32_t acc = b2[k];
        for (int j = 0; j < H; j++) acc += (int32_t)h[j] * (int32_t)w2[k * H + j];
        out[k] = acc;
    }
}

#ifdef USE_AVX2
static inline int32_t hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

#define LD16(p) _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p)))

static void infer_one_avx2(const int8_t *x, const int8_t *w1, const int32_t *b1,
                           const int8_t *w2, const int32_t *b2, float m1, int32_t *out) {
    int16_t xs[IN] __attribute__((aligned(32)));
    for (int i = 0; i < IN; i += 16)
        _mm256_store_si256((__m256i *)(xs + i), LD16(x + i));

    int8_t h[H];
    for (int j = 0; j < H; j += 4) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        const int8_t *r0 = w1 + (size_t)(j + 0) * IN;
        const int8_t *r1 = w1 + (size_t)(j + 1) * IN;
        const int8_t *r2 = w1 + (size_t)(j + 2) * IN;
        const int8_t *r3 = w1 + (size_t)(j + 3) * IN;
        for (int i = 0; i < IN; i += 16) {
            __m256i xv = _mm256_load_si256((const __m256i *)(xs + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(xv, LD16(r0 + i)));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(xv, LD16(r1 + i)));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(xv, LD16(r2 + i)));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(xv, LD16(r3 + i)));
        }
        int32_t acc[4] = { hsum(a0) + b1[j], hsum(a1) + b1[j + 1],
                           hsum(a2) + b1[j + 2], hsum(a3) + b1[j + 3] };
        for (int r = 0; r < 4; r++) {
            int32_t v = acc[r] < 0 ? 0 : acc[r];
            float f = nearbyintf((float)v * m1);
            if (f > 127.0f) f = 127.0f;
            h[j + r] = (int8_t)f;
        }
    }
    for (int k = 0; k < OUT; k++) {
        int32_t acc = b2[k];
        for (int j = 0; j < H; j++) acc += (int32_t)h[j] * (int32_t)w2[k * H + j];
        out[k] = acc;
    }
}

#endif

#ifdef USE_AVX2
#define INFER infer_one_avx2
#else
#define INFER infer_one
#endif

int main(void) {
    int8_t  *w1 = load("export/w1.bin", H * IN);
    int32_t *b1 = load("export/b1.bin", H * 4);
    int8_t  *w2 = load("export/w2.bin", OUT * H);
    int32_t *b2 = load("export/b2.bin", OUT * 4);
    float   *mp = load("export/m1.bin", 4);
    int8_t  *X  = load("export/test_x_q.bin", (size_t)N * IN);
    uint8_t *Y  = load("export/test_y.bin", N);
    int32_t *ref = load("export/ref_logits.bin", (size_t)N * OUT * 4);
    float m1 = *mp;
    int32_t *out = malloc((size_t)N * OUT * 4);

    enum { R = 21 };
    double t[R];
    for (int r = 0; r < R; r++) {
        double s = now();
        #pragma omp parallel for schedule(runtime)
        for (int n = 0; n < N; n++)
            INFER(X + (size_t)n * IN, w1, b1, w2, b2, m1, out + n * OUT);
        t[r] = now() - s;
    }
    qsort(t, R, sizeof(double), cmp);

    int mismatches = 0, correct = 0;
    for (int n = 0; n < N; n++) {
        int best = 0;
        for (int k = 0; k < OUT; k++) {
            if (out[n * OUT + k] != ref[n * OUT + k]) mismatches++;
            if (out[n * OUT + k] > out[n * OUT + best]) best = k;
        }
        correct += (best == Y[n]);
    }
    double med = t[R / 2];
    printf("mismatching logits: %d (must be 0)\n", mismatches);
    printf("accuracy: %.4f\n", (double)correct / N);
    printf("median time for %d images: %.3f ms  (%.2f us/image)\n", N, med * 1e3, med / N * 1e6);
    return 0;
}