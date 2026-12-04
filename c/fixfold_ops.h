/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * fixfold_ops.h - the operators of fixfold's C target, hand-written (C11).
 *
 * `fixfold c` (Gen.C) writes this file next to the generated NAME.c, which holds the weights,
 * the buffer sizes and one call per operator: the same split as the Clash target (blocks in
 * clash/, a generated top level). The source is c/fixfold_ops.h in fixfold; Gen.C embeds
 * it at compile time. Valid C11 (C99 too) and C++11 (FIXFOLD_RESTRICT), so an editor that reads a lone
 * header as C++ shows no errors; NAME.c is built as C, and C++ programs call it through NAME.h.
 * MSVC: build NAME.c with /std:c11 (for _Static_assert; not tested here).
 *
 * Written next to a generated network, this file is output of fixfold: you may use it under
 * terms of your choice (fixfold Output Exception, LICENSE-EXCEPTION in fixfold).
 *
 * Arithmetic as fixfold's reference model (Gen.Quant.forwardNet), bit-exact:
 *
 *   acc    = (bias << frac) + sum x * w     int64, exact (the biases come shifted)
 *   result = saturateB (acc >> frac)        arithmetic shift (static assertion below)
 *   result = activation (result)            linear, ReLU, LeakyReLU (>> k), or a table
 *
 * B (bits) is the network's value width, 2 .. 16; the generated NAME.c passes 16 for its last
 * layer with multipliers (the outputs). The values are stored in int16_t for every B.
 *
 * The accumulation is exact, so the order of the sum is free; fixfold_conv2d uses that to apply each
 * weight to a whole output row, a loop compilers vectorise. With gcc, clang and MSVC every function
 * is always inlined (FIXFOLD_INLINE): the shapes are constants at every call, so the compiler
 * specialises the loops. Other compilers get plain static inline and decide themselves.
 *
 * Indices are int: every buffer and weight array has fewer than 2^31 elements (Gen.C refuses
 * larger networks), and int must have 32 bits (checked below; a 16-bit int, as on AVR or
 * MSP430, would overflow already for the MNIST MLP's 50,176 weights). When fixfold writes this
 * file it adds FIXFOLD_OPS_HASH at the end, which every generated NAME.c checks.
 */
#ifndef FIXFOLD_OPS_H
#define FIXFOLD_OPS_H

#include <limits.h>
#include <stdint.h>
#include <string.h>

#if INT_MAX < 2147483647
#error "fixfold_ops.h needs a 32-bit int: its indices go up to 2^31 - 1 (fixfold checks the sizes)"
#endif

#ifdef __cplusplus
static_assert((-1 >> 1) == -1 && ((int64_t)-1 >> 1) == -1, "needs an arithmetic right shift (gcc, clang)");
#else
_Static_assert((-1 >> 1) == -1 && ((int64_t)-1 >> 1) == -1, "needs an arithmetic right shift (gcc, clang)");
#endif

/* C++ has no restrict, and MSVC's C knows it only from /std:c11 on; all three know __restrict */
#if defined(__cplusplus) || defined(_MSC_VER)
#define FIXFOLD_RESTRICT __restrict
#else
#define FIXFOLD_RESTRICT restrict
#endif

/* gcc, clang: always inlined, and "unused" (no warning where a file uses only some of them, or
 * for the header alone); MSVC: __forceinline; others: static inline */
#if defined(__GNUC__)
#define FIXFOLD_INLINE static inline __attribute__((always_inline, unused))
#elif defined(_MSC_VER)
#define FIXFOLD_INLINE static __forceinline
#else
#define FIXFOLD_INLINE static inline
#endif

/* Activations: FIXFOLD_LEAKY takes the shift k (x / 2^k below 0), FIXFOLD_TABLE a table of 1024 entries
 * (Sigmoid, Tanh: Gen.Quant.actTable). */
enum { FIXFOLD_LINEAR, FIXFOLD_RELU, FIXFOLD_LEAKY, FIXFOLD_TABLE };

/* saturateB (acc >> frac): to [-2^(bits-1), 2^(bits-1) - 1], bits = 2 .. 16 */
FIXFOLD_INLINE int16_t fixfold_sat(int64_t acc, int frac, int bits)
{
    const int64_t hi = ((int64_t)1 << (bits - 1)) - 1, lo = -hi - 1;
    int64_t s = acc >> frac;
    return (int16_t)(s > hi ? hi : s < lo ? lo : s);
}

/* Table entry of v (Gen.Quant.actIndex): v clamped to [-8, 8), then (v + 8) in steps of 1/64. */
FIXFOLD_INLINE int fixfold_tindex(int32_t v, int frac)
{
    const int32_t one = (int32_t)1 << frac;
    int32_t off = v + 8 * one;
    off = off < 0 ? 0 : off > 16 * one - 1 ? 16 * one - 1 : off;
    return frac >= 6 ? off >> (frac - 6) : off << (6 - frac);
}

FIXFOLD_INLINE int16_t fixfold_act(int16_t v, int frac, int act, int leak, const int16_t *table)
{
    switch (act) {
    case FIXFOLD_RELU: return v < 0 ? 0 : v;
    case FIXFOLD_LEAKY: return v < 0 ? (int16_t)(v >> leak) : v;
    case FIXFOLD_TABLE: return table[fixfold_tindex(v, frac)];
    default: return v;
    }
}

/* Dense: x[I] -> y[O], w[O][I], b[O]; results saturated to bits. */
FIXFOLD_INLINE void fixfold_dense(const int16_t *FIXFOLD_RESTRICT x, int16_t *FIXFOLD_RESTRICT y, const int16_t *FIXFOLD_RESTRICT w,
                        const int64_t *FIXFOLD_RESTRICT b, int I, int O, int frac, int bits, int act, int leak,
                        const int16_t *table)
{
    for (int o = 0; o < O; o++) {
        int64_t acc = b[o];
        for (int i = 0; i < I; i++) acc += (int32_t)x[i] * w[o * I + i];
        y[o] = fixfold_act(fixfold_sat(acc, frac, bits), frac, act, leak, table);
    }
}

/* Convolution, stride 1, zero padding P on every side: x[C][H][W] -> y[O][Ho][Wo] with
 * Ho = H + 2P - K + 1 (Wo alike), w[O][C][K][K], b[O]; results saturated to bits.
 * Scratch: pad holds C * (H + 2P) * (W + 2P) values (unused if P == 0), acc Wo values. */
FIXFOLD_INLINE void fixfold_conv2d(const int16_t *FIXFOLD_RESTRICT x, int16_t *FIXFOLD_RESTRICT y, const int16_t *FIXFOLD_RESTRICT w,
                         const int64_t *FIXFOLD_RESTRICT b, int C, int H, int W, int O, int K, int P, int frac,
                         int bits, int act, int leak, const int16_t *table, int16_t *FIXFOLD_RESTRICT pad,
                         int64_t *FIXFOLD_RESTRICT acc)
{
    const int Hp = H + 2 * P, Wp = W + 2 * P, Ho = Hp - K + 1, Wo = Wp - K + 1;
    const int16_t *xp = x;
    if (P > 0) { /* the input inside a zero border, so no tap needs a bounds test */
        memset(pad, 0, sizeof(int16_t) * (size_t)(C * Hp * Wp));
        for (int c = 0; c < C; c++)
            for (int r = 0; r < H; r++)
                memcpy(&pad[(c * Hp + r + P) * Wp + P], &x[(c * H + r) * W], sizeof(int16_t) * (size_t)W);
        xp = pad;
    }
    for (int o = 0; o < O; o++)
        for (int oy = 0; oy < Ho; oy++) {
            for (int ox = 0; ox < Wo; ox++) acc[ox] = b[o];
            for (int c = 0; c < C; c++)
                for (int i = 0; i < K; i++) {
                    const int16_t *row = &xp[(c * Hp + oy + i) * Wp];
                    for (int j = 0; j < K; j++) { /* one weight over the whole output row */
                        const int32_t wv = w[((o * C + c) * K + i) * K + j];
                        for (int ox = 0; ox < Wo; ox++) acc[ox] += (int32_t)row[ox + j] * wv;
                    }
                }
            int16_t *yr = &y[(o * Ho + oy) * Wo];
            for (int ox = 0; ox < Wo; ox++) yr[ox] = fixfold_act(fixfold_sat(acc[ox], frac, bits), frac, act, leak, table);
        }
}

/* Max pooling K x K, stride K (rows and columns past the last full window dropped):
 * x[C][H][W] -> y[C][H / K][W / K]. */
FIXFOLD_INLINE void fixfold_maxpool(const int16_t *FIXFOLD_RESTRICT x, int16_t *FIXFOLD_RESTRICT y, int C, int H, int W, int K)
{
    const int Ho = H / K, Wo = W / K;
    for (int c = 0; c < C; c++)
        for (int oy = 0; oy < Ho; oy++)
            for (int ox = 0; ox < Wo; ox++) {
                const int16_t *p = &x[(c * H + oy * K) * W + ox * K];
                int16_t m = p[0];
                for (int i = 0; i < K; i++)
                    for (int j = 0; j < K; j++)
                        if (p[i * W + j] > m) m = p[i * W + j];
                y[(c * Ho + oy) * Wo + ox] = m;
            }
}

#endif /* FIXFOLD_OPS_H */
