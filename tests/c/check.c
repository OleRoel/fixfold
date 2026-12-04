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
 * argmax exactly. Prints one line; exit status 0 only if everything matches.
 */
#include <stdio.h>
#include <string.h>

#include "net.h"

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
    const long vmax = (1L << (NET_BITS - 1)) - 1; /* the inputs are NET_BITS wide */
    unsigned long hash = 0;
    int total = 0, exact = 0, argmax_ok = 0, first_bad = 0;
    char key[32];
    while (fscanf(f, "%31s", key) == 1) {
        if (!strcmp(key, "hash")) {
            if (fscanf(f, "%lx", &hash) != 1) goto malformed;
        } else if (!strcmp(key, "in")) {
            for (int i = 0; i < NET_INPUTS; i++) {
                int v;
                if (fscanf(f, "%d", &v) != 1 || v < -vmax - 1 || v > vmax) goto malformed;
                x[i] = (net_value)v;
            }
            if (fscanf(f, "%31s", key) != 1 || strcmp(key, "out")) goto malformed;
            net_forward(x, y);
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
    printf("\n");
    return !(hash == NET_HASH && exact == total && argmax_ok == total && total > 0);

malformed:
    fprintf(stderr, "%s: malformed golden file, or not %d inputs of %d bits / %d outputs (vector %d)\n", argv[1],
            NET_INPUTS, NET_BITS, NET_OUTPUTS, total + 1);
    return 2;
}
