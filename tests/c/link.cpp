// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
// link.cpp - the generated C network (fixfold c, Gen.C) from C++: net.h's extern "C" block.
//
//   link golden.txt
//
// Built with g++ / clang++ and linked with net.o compiled as C (tests/c/run.sh). Without the
// extern "C" block in net.h the link fails (C++ looks for mangled names). Runs the first input
// vector of the golden file and compares its outputs, so the C++ side also sees the right values.
// Exit status 0 if they match, 1 if not, 2 for an unreadable or malformed golden file (as check.c).
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "net.h"

static int malformed(const char *path)
{
    std::fprintf(stderr, "%s: malformed golden file, or not %d inputs of %d bits / %d outputs (vector 1)\n", path,
                 NET_INPUTS, NET_BITS, NET_OUTPUTS);
    return 2;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: link golden.txt\n");
        return 2;
    }
    std::ifstream f(argv[1]);
    if (!f) {
        std::perror(argv[1]);
        return 2;
    }
    static net_value x[NET_INPUTS];
    static int16_t y[NET_OUTPUTS];
#ifdef NET_INPUT_MAX // a gate network: pixels
    const long vmax = NET_INPUT_MAX, vmin = 0;
#else
    const long vmax = (1L << (NET_BITS - 1)) - 1, vmin = -vmax - 1; // the inputs are NET_BITS wide
#endif
    std::string key;
    while (f >> key && key != "in") std::getline(f, key);
    for (int i = 0; i < NET_INPUTS; i++) {
        int v;
        if (!(f >> v) || v < vmin || v > vmax) return malformed(argv[1]);
        x[i] = static_cast<net_value>(v);
    }
    if (!(f >> key) || key != "out") return malformed(argv[1]);
#ifdef NET_ROWS // streamed (fixfold c --stream): rows [C][W] of x [C][H][W]
    static net_value row[NET_CHANNELS * NET_COLS];
    for (int r = 0; r < NET_ROWS; r++) {
        for (int c = 0; c < NET_CHANNELS; c++)
            for (int i = 0; i < NET_COLS; i++) row[c * NET_COLS + i] = x[(c * NET_ROWS + r) * NET_COLS + i];
        if (net_row(row, y) != (r == NET_ROWS - 1)) {
            std::printf("net_row reported the end at the wrong row (%d)\n", r);
            return 1;
        }
    }
#else
    net_forward(x, y);
#endif
    for (int o = 0; o < NET_OUTPUTS; o++) {
        int e;
        if (!(f >> e)) return malformed(argv[1]);
        if (e != y[o]) {
            std::printf("vector 1 differs at output %d\n", o);
            return 1;
        }
    }
    std::printf("linked from C++, vector 1 bit-exact, argmax %d\n", net_argmax(y));
    return 0;
}
