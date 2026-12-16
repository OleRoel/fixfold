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
 *   acc    = (bias << frac) + sum x * w     exact (the biases come shifted): int32 where Gen.C
 *                                           proved |acc| < 2^31 for the layer (a32), else int64
 *   result = saturateB (acc >> frac)        arithmetic shift (static assertion below)
 *   result = activation (result)            linear, ReLU, LeakyReLU (>> k), or a table
 *
 * B (bits) is the network's value width, 2 .. 16; the generated NAME.c passes 16 for its last
 * layer with multipliers (the outputs). Values are stored in int8_t if B <= 8, else in int16_t;
 * the outputs of the last layer with multipliers (and of everything after it) in int16_t. The
 * operators take the storage width of their input and output as xb / yb (1: int8_t, 2: int16_t;
 * the weights and a table are stored as the input), constant at every call.
 *
 * The accumulation is exact, so the order of the sum is free; fixfold_conv2d uses that to apply each
 * weight to a whole output row, a loop compilers vectorise. On AVR, which has no vector unit, it
 * sums each output value in registers instead (FIXFOLD_CONV_DIRECT, 1 by default there; define
 * it as 0 or 1 to choose). With gcc, clang and MSVC every function
 * is always inlined (FIXFOLD_INLINE): the shapes and widths are constants at every call, so the
 * compiler specialises the loops. Other compilers get plain static inline and decide themselves.
 *
 * Indices are int. Gen.C refuses arrays of 2^31 elements or more, and every NAME.c checks with
 * #if that int and the compiler's object size are large enough for its own arrays: a 16-bit int
 * (AVR, MSP430) takes networks whose arrays have at most 32,767 elements (and bytes).
 *
 * AVR (avr-gcc): the weights, biases and tables go into flash (FIXFOLD_FLASH, avr-gcc's __flash,
 * a GNU C extension: build NAME.c with -std=gnu11, as the Arduino IDE builds .c files). __flash
 * reaches the first 64 KB of flash. When fixfold writes this file it adds FIXFOLD_OPS_HASH at
 * the end, which every generated NAME.c checks.
 */
#ifndef FIXFOLD_OPS_H
#define FIXFOLD_OPS_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
static_assert((-1 >> 1) == -1 && ((int32_t)-1 >> 1) == -1 && ((int64_t)-1 >> 1) == -1,
              "needs an arithmetic right shift (gcc, clang)");
#else
_Static_assert((-1 >> 1) == -1 && ((int32_t)-1 >> 1) == -1 && ((int64_t)-1 >> 1) == -1,
               "needs an arithmetic right shift (gcc, clang)");
#endif

/* Where the constants live: flash on AVR (__flash), ordinary memory elsewhere. Without __flash,
 * avr-gcc would copy every weight into RAM at start-up. */
#if defined(__AVR__)
#if defined(__cplusplus)
#error "fixfold on AVR: build NAME.c as C (-std=gnu11); C++ has no __flash, the weights would go to RAM"
#elif defined(__STRICT_ANSI__)
#error "fixfold on AVR: build NAME.c with -std=gnu11, not c11 (the weights go into flash with __flash, a GNU C extension)"
#endif
#define FIXFOLD_FLASH __flash
#else
#define FIXFOLD_FLASH
#endif

/* C++ has no restrict, and MSVC's C knows it only from /std:c11 on; all three know __restrict */
#if defined(__cplusplus) || defined(_MSC_VER)
#define FIXFOLD_RESTRICT __restrict
#else
#define FIXFOLD_RESTRICT restrict
#endif

/* Storage of the generated NAME.c's buffers and counters: static, one call at a time. With
 * -DFIXFOLD_STATE='static _Thread_local' (C11) every thread has its own, so threads can run
 * the network at the same time (the weights stay shared constants). */
#ifndef FIXFOLD_STATE
#define FIXFOLD_STATE static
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

/* fixfold_conv2d's loop order: 1, one output value at a time, its sum in registers (AVR: about
 * 3x faster there); 0, one weight over a whole output row, sums in a scratch row (vectorises). */
#ifndef FIXFOLD_CONV_DIRECT
#ifdef __AVR__
#define FIXFOLD_CONV_DIRECT 1
#else
#define FIXFOLD_CONV_DIRECT 0
#endif
#endif

/* Activations: FIXFOLD_LEAKY takes the shift k (x / 2^k below 0), FIXFOLD_TABLE a table of 1024 entries
 * (Sigmoid, Tanh: Gen.Quant.actTable). */
enum { FIXFOLD_LINEAR, FIXFOLD_RELU, FIXFOLD_LEAKY, FIXFOLD_TABLE };

/* Element i of an array of int8_t (vb == 1) or int16_t (vb == 2): in memory, in FIXFOLD_FLASH,
 * and a store. */
FIXFOLD_INLINE int32_t fixfold_get(const void *p, int i, int vb)
{
    return vb == 1 ? ((const int8_t *)p)[i] : ((const int16_t *)p)[i];
}

FIXFOLD_INLINE int32_t fixfold_getc(const FIXFOLD_FLASH void *p, int i, int vb)
{
    return vb == 1 ? ((const FIXFOLD_FLASH int8_t *)p)[i] : ((const FIXFOLD_FLASH int16_t *)p)[i];
}

FIXFOLD_INLINE void fixfold_put(void *p, int i, int vb, int32_t v)
{
    if (vb == 1) ((int8_t *)p)[i] = (int8_t)v;
    else ((int16_t *)p)[i] = (int16_t)v;
}

/* The product of two values of vb bytes. For int8_t values the product fits 16 bits: the casts
 * let the compiler use an 8 x 8 -> 16-bit multiply (one MULS on AVR). */
FIXFOLD_INLINE int32_t fixfold_mul(int32_t a, int32_t b, int vb)
{
    return vb == 1 ? (int16_t)((int8_t)a * (int8_t)b) : a * b;
}

/* saturateB (acc >> frac): to [-2^(bits-1), 2^(bits-1) - 1], bits = 2 .. 16 */
FIXFOLD_INLINE int32_t fixfold_sat(int64_t acc, int frac, int bits)
{
    const int64_t hi = ((int64_t)1 << (bits - 1)) - 1, lo = -hi - 1;
    int64_t s = acc >> frac;
    return (int32_t)(s > hi ? hi : s < lo ? lo : s);
}

/* fixfold_sat for a sum known to fit int32 (a32): no 64-bit arithmetic (library calls on AVR). */
FIXFOLD_INLINE int32_t fixfold_sat32(int32_t acc, int frac, int bits)
{
    const int32_t hi = ((int32_t)1 << (bits - 1)) - 1, lo = -hi - 1;
    int32_t s = acc >> frac;
    return s > hi ? hi : s < lo ? lo : s;
}

/* Table entry of v (Gen.Quant.actIndex): v clamped to [-8, 8), then (v + 8) in steps of 1/64. */
FIXFOLD_INLINE int fixfold_tindex(int32_t v, int frac)
{
    const int32_t one = (int32_t)1 << frac;
    int32_t off = v + 8 * one;
    off = off < 0 ? 0 : off > 16 * one - 1 ? 16 * one - 1 : off;
    return (int)(frac >= 6 ? off >> (frac - 6) : off << (6 - frac));
}

/* The activation of v; a table holds values of tb bytes (1 or 2). */
FIXFOLD_INLINE int32_t fixfold_act(int32_t v, int frac, int act, int leak, const FIXFOLD_FLASH void *table, int tb)
{
    switch (act) {
    case FIXFOLD_RELU: return v < 0 ? 0 : v;
    case FIXFOLD_LEAKY: return v < 0 ? v >> leak : v;
    case FIXFOLD_TABLE: return fixfold_getc(table, fixfold_tindex(v, frac), tb);
    default: return v;
    }
}

/* Dense: x[I] -> y[O], w[O][I], b[O]; results saturated to bits. x, w and the table of xb bytes,
 * y of yb bytes; a32: the sums fit int32 (Gen.C's bound), else they are int64. */
FIXFOLD_INLINE void fixfold_dense(const void *FIXFOLD_RESTRICT x, int xb, void *FIXFOLD_RESTRICT y, int yb,
                                  const FIXFOLD_FLASH void *w, const FIXFOLD_FLASH int64_t *b, int I, int O,
                                  int frac, int bits, int act, int leak, const FIXFOLD_FLASH void *table, int a32)
{
    for (int o = 0; o < O; o++) {
        int32_t r;
        if (a32) { /* the bias fits as well: it is part of the bound */
            int32_t s = (int32_t)b[o];
            for (int i = 0; i < I; i++) s += fixfold_mul(fixfold_get(x, i, xb), fixfold_getc(w, o * I + i, xb), xb);
            r = fixfold_sat32(s, frac, bits);
        } else {
            int64_t s = b[o];
            for (int i = 0; i < I; i++) s += fixfold_mul(fixfold_get(x, i, xb), fixfold_getc(w, o * I + i, xb), xb);
            r = fixfold_sat(s, frac, bits);
        }
        fixfold_put(y, o, yb, fixfold_act(r, frac, act, leak, table, xb));
    }
}

/* Convolution, stride 1, zero padding P on every side, G groups: x[C][H][W] -> y[O][Ho][Wo] with
 * Ho = H + 2P - K + 1 (Wo alike), w[O][C/G][K][K], b[O]; output o sums over the C/G input
 * channels of its group, (o / (O/G)) * (C/G) and on (G = 1: all of them; G = C: depthwise).
 * Results saturated to bits. x, w, the table and pad of xb bytes, y of yb bytes.
 * Scratch: pad holds C * (H + 2P) * (W + 2P) values (unused if P == 0); the accumulators of one
 * output row, Wo values: acc32 if a32 (the sums fit int32, Gen.C's bound), else acc64 (the other
 * one is unused; both unused with FIXFOLD_CONV_DIRECT). */
FIXFOLD_INLINE void fixfold_conv2d(const void *FIXFOLD_RESTRICT x, int xb, void *FIXFOLD_RESTRICT y, int yb,
                                   const FIXFOLD_FLASH void *w, const FIXFOLD_FLASH int64_t *b, int C, int H,
                                   int W, int O, int K, int P, int G, int frac, int bits, int act, int leak,
                                   const FIXFOLD_FLASH void *table, void *FIXFOLD_RESTRICT pad, int a32,
                                   int32_t *FIXFOLD_RESTRICT acc32, int64_t *FIXFOLD_RESTRICT acc64)
{
    const int Hp = H + 2 * P, Wp = W + 2 * P, Ho = Hp - K + 1, Wo = Wp - K + 1;
    const int Cg = C / G, Og = O / G; /* input channels per group, outputs per group */
    const void *xp = x;
    if (P > 0) { /* the input inside a zero border, so no tap needs a bounds test */
        memset(pad, 0, (size_t)xb * (size_t)(C * Hp * Wp));
        for (int c = 0; c < C; c++)
            for (int r = 0; r < H; r++)
                memcpy((char *)pad + (size_t)xb * (size_t)((c * Hp + r + P) * Wp + P),
                       (const char *)x + (size_t)xb * (size_t)((c * H + r) * W), (size_t)xb * (size_t)W);
        xp = pad;
    }
    if (FIXFOLD_CONV_DIRECT) { /* running offsets: index products cost several MULs on AVR */
        for (int o = 0; o < O; o++) {
            const int wo = o * Cg * K * K;
            const int x0 = (o / Og) * Cg * Hp * Wp; /* the first input channel of o's group */
            const int64_t bo = b[o];
            int yo = o * Ho * Wo;
            for (int oy = 0; oy < Ho; oy++)
                for (int ox = 0; ox < Wo; ox++, yo++) {
                    int32_t r;
                    if (a32) { /* the bias fits as well: it is part of the bound */
                        int32_t s = (int32_t)bo;
                        int wi = wo;
                        for (int c = 0, xc = x0 + oy * Wp + ox; c < Cg; c++, xc += Hp * Wp)
                            for (int i = 0, xi = xc; i < K; i++, xi += Wp)
                                for (int j = 0; j < K; j++, wi++)
                                    s += fixfold_mul(fixfold_get(xp, xi + j, xb), fixfold_getc(w, wi, xb), xb);
                        r = fixfold_sat32(s, frac, bits);
                    } else {
                        int64_t s = bo;
                        int wi = wo;
                        for (int c = 0, xc = x0 + oy * Wp + ox; c < Cg; c++, xc += Hp * Wp)
                            for (int i = 0, xi = xc; i < K; i++, xi += Wp)
                                for (int j = 0; j < K; j++, wi++)
                                    s += fixfold_mul(fixfold_get(xp, xi + j, xb), fixfold_getc(w, wi, xb), xb);
                        r = fixfold_sat(s, frac, bits);
                    }
                    fixfold_put(y, yo, yb, fixfold_act(r, frac, act, leak, table, xb));
                }
        }
        return;
    }
    for (int o = 0; o < O; o++)
        for (int oy = 0; oy < Ho; oy++) {
            /* the bias fits as well: it is part of the bound */
            for (int ox = 0; ox < Wo; ox++)
                if (a32) acc32[ox] = (int32_t)b[o];
                else acc64[ox] = b[o];
            for (int c = 0; c < Cg; c++)
                for (int i = 0; i < K; i++) {
                    const int row = (((o / Og) * Cg + c) * Hp + oy + i) * Wp;
                    for (int j = 0; j < K; j++) { /* one weight over the whole output row */
                        const int32_t wv = fixfold_getc(w, ((o * Cg + c) * K + i) * K + j, xb);
                        if (a32)
                            for (int ox = 0; ox < Wo; ox++) acc32[ox] += fixfold_mul(fixfold_get(xp, row + ox + j, xb), wv, xb);
                        else
                            for (int ox = 0; ox < Wo; ox++) acc64[ox] += fixfold_mul(fixfold_get(xp, row + ox + j, xb), wv, xb);
                    }
                }
            const int yr = (o * Ho + oy) * Wo;
            for (int ox = 0; ox < Wo; ox++)
                fixfold_put(y, yr + ox, yb,
                            fixfold_act(a32 ? fixfold_sat32(acc32[ox], frac, bits) : fixfold_sat(acc64[ox], frac, bits),
                                        frac, act, leak, table, xb));
        }
}

/* Max pooling K x K, stride K (rows and columns past the last full window dropped):
 * x[C][H][W] -> y[C][H / K][W / K]; x of xb bytes, y of yb bytes. */
FIXFOLD_INLINE void fixfold_maxpool(const void *FIXFOLD_RESTRICT x, int xb, void *FIXFOLD_RESTRICT y, int yb,
                                    int C, int H, int W, int K)
{
    const int Ho = H / K, Wo = W / K;
    for (int c = 0; c < C; c++)
        for (int oy = 0; oy < Ho; oy++)
            for (int ox = 0; ox < Wo; ox++) {
                const int p = (c * H + oy * K) * W + ox * K;
                int32_t m = fixfold_get(x, p, xb);
                for (int i = 0; i < K; i++)
                    for (int j = 0; j < K; j++) {
                        const int32_t v = fixfold_get(x, p + i * W + j, xb);
                        if (v > m) m = v;
                    }
                fixfold_put(y, (c * Ho + oy) * Wo + ox, yb, m);
            }
}

/* ---- Streaming (fixfold c --stream): one image row at a time ----
 * A row of a tensor [C][H][W] is [C][W]: row y holds x[c][y][.] for every c. Convolutions keep a
 * window of K rows, pooling one output row, the first dense layer its partial sums: the RAM a
 * network needs is a few rows per layer instead of whole tensors (as the FPGA's windows). */

/* Window [C][K][W + 2P] of a convolution: the rows move up by one, row ([C][W] values of xb
 * bytes; 0: a zero row, the padding above and below) becomes the last. The P border columns are
 * never written, so they stay zero (the window is a zero-initialised static array). */
FIXFOLD_INLINE void fixfold_win_push(void *FIXFOLD_RESTRICT win, int xb, int C, int K, int W, int P,
                                     const void *FIXFOLD_RESTRICT row)
{
    const int Wp = W + 2 * P;
    for (int c = 0; c < C; c++) {
        char *w = (char *)win + (size_t)xb * (size_t)(c * K * Wp);
        memmove(w, w + (size_t)xb * (size_t)Wp, (size_t)xb * (size_t)((K - 1) * Wp));
        char *last = w + (size_t)xb * (size_t)((K - 1) * Wp + P);
        if (row) memcpy(last, (const char *)row + (size_t)xb * (size_t)(c * W), (size_t)xb * (size_t)W);
        else memset(last, 0, (size_t)xb * (size_t)W);
    }
}

/* Max pooling K x K, stride K, row by row: row r (in [0, K * (H / K)), [C][W] of xb bytes) into
 * acc ([C][W / K] of yb bytes); first: r % K == 0 (acc is overwritten). acc holds an output row
 * after r % K == K - 1. Columns past the last full window are dropped. */
FIXFOLD_INLINE void fixfold_pool_row(const void *FIXFOLD_RESTRICT row, int xb, void *FIXFOLD_RESTRICT acc, int yb,
                                     int first, int C, int W, int K)
{
    const int Wo = W / K;
    for (int c = 0; c < C; c++)
        for (int ox = 0; ox < Wo; ox++) {
            const int p = c * W + ox * K;
            int32_t m = fixfold_get(row, p, xb);
            for (int j = 1; j < K; j++) {
                const int32_t v = fixfold_get(row, p + j, xb);
                if (v > m) m = v;
            }
            const int q = c * Wo + ox;
            if (first || m > fixfold_get(acc, q, yb)) fixfold_put(acc, q, yb, m);
        }
}

/* Dense layer w[O][I] over an input [C][H][W] (I = C * H * W) that arrives row by row: row y
 * ([C][W] of xb bytes) adds its products to the partial sums (acc32 if a32, else acc64; the bound
 * of Gen.C holds for every partial sum too). */
FIXFOLD_INLINE void fixfold_dense_row(const void *FIXFOLD_RESTRICT row, int xb, const FIXFOLD_FLASH void *w, int I,
                                      int O, int H, int W, int C, int y, int a32, int32_t *FIXFOLD_RESTRICT acc32,
                                      int64_t *FIXFOLD_RESTRICT acc64)
{
    for (int o = 0; o < O; o++) {
        if (a32) {
            int32_t s = 0;
            for (int c = 0; c < C; c++) {
                const int wi = o * I + (c * H + y) * W;
                for (int x = 0; x < W; x++)
                    s += fixfold_mul(fixfold_get(row, c * W + x, xb), fixfold_getc(w, wi + x, xb), xb);
            }
            acc32[o] += s;
        } else {
            int64_t s = 0;
            for (int c = 0; c < C; c++) {
                const int wi = o * I + (c * H + y) * W;
                for (int x = 0; x < W; x++)
                    s += fixfold_mul(fixfold_get(row, c * W + x, xb), fixfold_getc(w, wi + x, xb), xb);
            }
            acc64[o] += s;
        }
    }
}

/* The end of fixfold_dense_row's layer: y[o] = activation (saturateB ((b[o] + acc[o]) >> frac)),
 * then the partial sums back to 0 for the next input. */
FIXFOLD_INLINE void fixfold_dense_fin(void *FIXFOLD_RESTRICT y, int yb, const FIXFOLD_FLASH int64_t *b, int O,
                                      int frac, int bits, int act, int leak, const FIXFOLD_FLASH void *table,
                                      int tb, int a32, int32_t *FIXFOLD_RESTRICT acc32, int64_t *FIXFOLD_RESTRICT acc64)
{
    for (int o = 0; o < O; o++) {
        int32_t r;
        if (a32) {
            r = fixfold_sat32((int32_t)b[o] + acc32[o], frac, bits);
            acc32[o] = 0;
        } else {
            r = fixfold_sat(b[o] + acc64[o], frac, bits);
            acc64[o] = 0;
        }
        fixfold_put(y, o, yb, fixfold_act(r, frac, act, leak, table, tb));
    }
}

#endif /* FIXFOLD_OPS_H */
