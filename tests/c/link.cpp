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
    const long vmax = (1L << (NET_BITS - 1)) - 1; // the inputs are NET_BITS wide
    std::string key;
    while (f >> key && key != "in") std::getline(f, key);
    for (int i = 0; i < NET_INPUTS; i++) {
        int v;
        if (!(f >> v) || v < -vmax - 1 || v > vmax) return malformed(argv[1]);
        x[i] = static_cast<net_value>(v);
    }
    if (!(f >> key) || key != "out") return malformed(argv[1]);
    net_forward(x, y);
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
