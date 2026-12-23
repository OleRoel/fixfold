/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * check.c - the generated C network (fixfold c, Gen.C) against a golden file.
 *
 *   check golden.txt
 *
 * Built with one generated net.c / net.h (-I its directory). Reads the golden file (header
 * lines "hash 0x..", ..., then per vector "in x1 .. xN" and "out y1 .. yM argmax k"), runs
 * net_forward and net_argmax on every input and compares the hash, every output and the
 * argmax exactly. Prints one line; exit status 0 only if everything matches. A streamed network
 * (fixfold c --stream: net.h defines NET_ROWS) gets each vector row by row through net_row, which
 * must report the end exactly at the last row.
 */
#include <stdio.h>
#include <string.h>

#include "net.h"

#ifdef NET_ROWS
static int row_errors; /* net_row returned 1 before the last row, or 0 after it */

/* x in ONNX's order [C][H][W], fed as rows [C][W] */
static void forward(const net_value *x, int16_t *y)
{
    static net_value row[NET_CHANNELS * NET_COLS];
    for (int r = 0; r < NET_ROWS; r++) {
        for (int c = 0; c < NET_CHANNELS; c++)
            for (int i = 0; i < NET_COLS; i++) row[c * NET_COLS + i] = x[(c * NET_ROWS + r) * NET_COLS + i];
        if (net_row(row, y) != (r == NET_ROWS - 1)) row_errors++;
    }
}

/* half an image of noise, then net_reset: the vectors after it must not see it */
static void aborted_image(void)
{
    static net_value row[NET_CHANNELS * NET_COLS];
    static int16_t y[NET_OUTPUTS];
    for (int r = 0; r < NET_ROWS / 2 + 1; r++) {
        for (int i = 0; i < NET_CHANNELS * NET_COLS; i++) row[i] = (net_value)((i * 7 + r * 13) % 31 - 15);
        if (net_row(row, y)) row_errors++;
    }
    net_reset();
}
#else
static int row_errors;
#define forward net_forward
static void aborted_image(void) {}
#endif

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: check golden.txt\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    static net_value x[NET_INPUTS];
    static int16_t y[NET_OUTPUTS];
#ifdef NET_INPUT_MAX /* a gate network: pixels */
    const long vmax = NET_INPUT_MAX, vmin = 0;
#else
    const long vmax = (1L << (NET_BITS - 1)) - 1, vmin = -vmax - 1; /* the inputs are NET_BITS wide */
#endif
    unsigned long hash = 0;
    int total = 0, exact = 0, argmax_ok = 0, first_bad = 0;
    char key[32];
    aborted_image();
    while (fscanf(f, "%31s", key) == 1) {
        if (!strcmp(key, "hash")) {
            if (fscanf(f, "%lx", &hash) != 1) goto malformed;
        } else if (!strcmp(key, "in")) {
            for (int i = 0; i < NET_INPUTS; i++) {
                int v;
                if (fscanf(f, "%d", &v) != 1 || v < vmin || v > vmax) goto malformed;
                x[i] = (net_value)v;
            }
            if (fscanf(f, "%31s", key) != 1 || strcmp(key, "out")) goto malformed;
            forward(x, y);
            int ok = 1, am;
            for (int o = 0; o < NET_OUTPUTS; o++) {
                int e;
                if (fscanf(f, "%d", &e) != 1) goto malformed;
                ok &= e == y[o];
            }
            if (fscanf(f, "%31s %d", key, &am) != 2 || strcmp(key, "argmax")) goto malformed;
            total++;
            exact += ok;
            int am_ok = am == net_argmax(y);
            argmax_ok += am_ok;
            if (!(ok && am_ok) && !first_bad) first_bad = total;
        } else { /* other header lines, comments */
            int ch;
            while ((ch = fgetc(f)) != EOF && ch != '\n');
        }
    }
    fclose(f);
    printf("hash %s, %d/%d bit-exact, argmax %d/%d", hash == NET_HASH ? "ok" : "MISMATCH", exact, total,
           argmax_ok, total);
    if (first_bad) printf(" (first difference: vector %d)", first_bad);
    if (row_errors) printf(", net_row reported the end %d times at the wrong row", row_errors);
    printf("\n");
    return !(hash == NET_HASH && exact == total && argmax_ok == total && total > 0 && !row_errors);

malformed:
    fprintf(stderr, "%s: malformed golden file, or not %d inputs of %d bits / %d outputs (vector %d)\n", argv[1],
            NET_INPUTS, NET_BITS, NET_OUTPUTS, total + 1);
    return 2;
}
