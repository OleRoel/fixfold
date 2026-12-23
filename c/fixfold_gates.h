/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * fixfold_gates.h - the hand-written part of a gate network in C (fixfold's Gen.GatesC).
 *
 * Bit slicing: a fixfold_bits holds one bit of up to FIXFOLD_GATES_BATCH images, so one logic
 * operation evaluates a gate for all of them. FIXFOLD_GATES_BYTES (8, 16, 32, 64) is its size:
 * 8 is plain uint64_t (any C11 compiler), more needs GCC's vector extension (GCC, Clang); 32 fits
 * AVX2, 16 NEON and SSE.
 */
#ifndef FIXFOLD_GATES_H
#define FIXFOLD_GATES_H

#include <stdint.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef FIXFOLD_STATE
#define FIXFOLD_STATE static
#endif

#ifndef FIXFOLD_GATES_BYTES
#define FIXFOLD_GATES_BYTES 8
#endif
#define FIXFOLD_GATES_BATCH (8 * FIXFOLD_GATES_BYTES)
#define FIXFOLD_GATES_LANES (FIXFOLD_GATES_BYTES / 8)

#if FIXFOLD_GATES_BYTES == 8
typedef uint64_t fixfold_bits;
#define FIXFOLD_ZERO ((uint64_t)0)
#else
typedef uint64_t fixfold_bits __attribute__((vector_size(FIXFOLD_GATES_BYTES), aligned(FIXFOLD_GATES_BYTES)));
#define FIXFOLD_ZERO ((fixfold_bits){0})
#endif
#define FIXFOLD_ONES (~FIXFOLD_ZERO)

/* 64 x 64 bit matrices, one per lane: bit c of row r <-> bit r of row c */
static inline void fixfold_transpose(fixfold_bits *a)
{
    uint64_t m = 0xffffffffu;
    for (int j = 32; j; j >>= 1, m ^= m << j)
        for (int k = 0; k < 64; k = ((k | j) + 1) & ~j) {
            fixfold_bits t = ((a[k] >> j) ^ a[k | j]) & m;
            a[k | j] ^= t;
            a[k] ^= t << j;
        }
}

/* bit i: x[i] >= t, for 64 bytes */
static inline uint64_t fixfold_at_least(const uint8_t *x, uint8_t t)
{
#if defined(__AVX2__)
    const __m256i th = _mm256_set1_epi8((char)t);
    const __m256i a = _mm256_loadu_si256((const void *)x), b = _mm256_loadu_si256((const void *)(x + 32));
    const uint32_t l = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a, th), a));
    const uint32_t h = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(b, th), b));
    return (uint64_t)h << 32 | l;
#else
    uint64_t r = 0;
    for (int i = 0; i < 64; i++) r |= (uint64_t)(x[i] >= t) << i;
    return r;
#endif
}

/* n images of h x w bytes -> planes [np][h + 2p][w + 2p]; the border is not written (zeros) */
static inline void fixfold_planes(const uint8_t *in, int n, int h, int w, int p, const uint8_t *thr, int np, fixfold_bits *out)
{
    const int size = h * w, sw = w + 2 * p, plane = (h + 2 * p) * sw;
    fixfold_bits m[64];
    uint8_t tail[64] = {0};
    for (int b = 0; b < size; b += 64) {
        const int len = size - b < 64 ? size - b : 64;
        for (int k = 0; k < np; k++) {
            memset(m, 0, sizeof m);
            for (int i = 0; i < n; i++) {
                const uint8_t *src = in + (long)i * size + b;
                if (len < 64) src = memcpy(tail, src, (size_t)len);
                uint64_t v = fixfold_at_least(src, thr[k]);
                if (len < 64) v &= ((uint64_t)1 << len) - 1;
                ((uint64_t *)&m[i % 64])[i / 64] = v;
            }
            fixfold_transpose(m);
            for (int i = 0; i < len; i++) out[k * plane + ((b + i) / w + p) * sw + (b + i) % w + p] = m[i];
        }
    }
}

/* Kernel f (a function of the patch's centre) at every position, then OR over q x q: plane k of
 * out. sw: row length of in, p: its border; h x w: output size, r: the border of out. */
#define FIXFOLD_GATE_KERNEL(f, k, sw, p, q, h, w, r)                                              \
    for (int y = 0; y < (h); y++)                                                                 \
        for (int x = 0; x < (w); x++) {                                                           \
            fixfold_bits v = FIXFOLD_ZERO;                                                        \
            for (int i = 0; i < (q); i++)                                                         \
                for (int j = 0; j < (q); j++) v |= f(in + ((q) * y + i + (p)) * (sw) + (q) * x + j + (p)); \
            out[(k) * ((h) + 2 * (r)) * ((w) + 2 * (r)) + (y + (r)) * ((w) + 2 * (r)) + x + (r)] = v; \
        }

#endif /* FIXFOLD_GATES_H */
