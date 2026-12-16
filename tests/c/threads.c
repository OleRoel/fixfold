/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * threads.c - the generated C network on several threads at once, against a golden file.
 *
 *   threads golden.txt
 *
 * Built with -DFIXFOLD_STATE='static _Thread_local' -pthread and one generated net.c / net.h:
 * every thread then has its own buffers (and, streamed, its own row counters). THREADS threads
 * run all vectors of the golden file ROUNDS times each, at the same time, each starting at
 * another vector, and compare every output exactly. Without the define the threads share the
 * buffers and the results mix. Prints one line; exit status 0 only if everything matches.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "net.h"

#define THREADS 4
#define ROUNDS 20

static net_value *xs; /* [n][NET_INPUTS] */
static int16_t *ys;   /* [n][NET_OUTPUTS], the golden outputs */
static int n;

#ifdef NET_ROWS
/* x in ONNX's order [C][H][W], fed as rows [C][W] */
static void forward(const net_value *x, int16_t *y)
{
    net_value row[NET_CHANNELS * NET_COLS];
    for (int r = 0; r < NET_ROWS; r++) {
        for (int c = 0; c < NET_CHANNELS; c++)
            for (int i = 0; i < NET_COLS; i++) row[c * NET_COLS + i] = x[(c * NET_ROWS + r) * NET_COLS + i];
        net_row(row, y);
    }
}
#else
#define forward net_forward
#endif

static void *run(void *arg)
{
    long t = (long)arg, bad = 0;
    int16_t y[NET_OUTPUTS];
    for (int r = 0; r < ROUNDS; r++)
        for (int k = 0; k < n; k++) {
            int v = (k + (int)t * (n / THREADS + 1)) % n;
            forward(xs + (long)v * NET_INPUTS, y);
            bad += memcmp(y, ys + (long)v * NET_OUTPUTS, sizeof y) != 0;
        }
    return (void *)bad;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: threads golden.txt\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    int cap = 0;
    char key[32];
    while (fscanf(f, "%31s", key) == 1) {
        if (!strcmp(key, "in")) {
            if (n == cap) {
                cap = cap ? 2 * cap : 64;
                xs = realloc(xs, (size_t)cap * NET_INPUTS * sizeof *xs);
                ys = realloc(ys, (size_t)cap * NET_OUTPUTS * sizeof *ys);
                if (!xs || !ys) return 2;
            }
            for (int i = 0; i < NET_INPUTS; i++) {
                int v;
                if (fscanf(f, "%d", &v) != 1) goto malformed;
                xs[(long)n * NET_INPUTS + i] = (net_value)v;
            }
            if (fscanf(f, "%31s", key) != 1 || strcmp(key, "out")) goto malformed;
            for (int o = 0; o < NET_OUTPUTS; o++) {
                int e;
                if (fscanf(f, "%d", &e) != 1) goto malformed;
                ys[(long)n * NET_OUTPUTS + o] = (int16_t)e;
            }
            n++;
        } else { /* header lines, the argmax, comments */
            int ch;
            while ((ch = fgetc(f)) != EOF && ch != '\n');
        }
    }
    fclose(f);
    if (n == 0) goto malformed;
    pthread_t th[THREADS];
    for (long t = 0; t < THREADS; t++)
        if (pthread_create(&th[t], NULL, run, (void *)t)) return 2;
    long bad = 0;
    for (int t = 0; t < THREADS; t++) {
        void *b;
        pthread_join(th[t], &b);
        bad += (long)b;
    }
    long total = (long)THREADS * ROUNDS * n;
    printf("%d threads, %ld/%ld bit-exact\n", THREADS, total - bad, total);
    return bad != 0;

malformed:
    fprintf(stderr, "%s: malformed golden file (vector %d)\n", argv[1], n + 1);
    return 2;
}
