#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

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
        for (int n = 0; n < N; n++)
            infer_one(X + (size_t)n * IN, w1, b1, w2, b2, m1, out + n * OUT);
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