/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * digit.c - see digit.h.
 */
#include "digit.h"

#include <string.h>

#if NET_ROWS != 28 || NET_COLS != 28 || NET_CHANNELS != 1
#error "digit.c feeds a network with a 1x28x28 input, streamed (fixfold c --stream)"
#endif
#if NET_FRAC > 12
#error "digit.c converts to at most 12 fraction bits"
#endif

#define SIZE 28   /* the network's input */
#define BOX 20    /* MNIST: the digit's longer side */

struct digit_info digit_info;
void (*digit_preview)(const uint8_t *ink, int r);

static uint16_t scale;          /* ink = (paper - y) * scale >> 8 */
static uint8_t ylim;            /* the lightest grey that is ink (above the threshold) */
static uint16_t npairs;         /* pass 1's samples */
static uint32_t s, sx, sy;      /* moments of the ink */
static int16_t *net_out;
static uint8_t oy;              /* the input row being summed in pass 3 */

/* What each pass needs, one at a time. */
static union {
    struct { uint16_t hist[2][32]; uint32_t dev[2]; } lv;
    struct { int16_t bx[SIZE + 1], by[SIZE + 1]; uint16_t acc[SIZE]; } fd;
} m;

/* ---- pass 1: levels ---- */

void digit_levels_begin(void)
{
    memset(&m.lv, 0, sizeof m.lv);
    npairs = 0;
}

void digit_levels_pair(uint8_t b0, uint8_t b1)
{
    m.lv.hist[0][b0 >> 3]++;
    m.lv.hist[1][b1 >> 3]++;
    /* chroma stays near 128 on paper and ink; Y does not */
    m.lv.dev[0] += b0 >= 128 ? b0 - 128 : 128 - b0;
    m.lv.dev[1] += b1 >= 128 ? b1 - 128 : 128 - b1;
    npairs++;
}

int digit_levels_end(void)
{
    uint8_t p = m.lv.dev[1] > m.lv.dev[0];
    const uint16_t *h = m.lv.hist[p];
    uint32_t c = 0;
    uint8_t b = 0, lo = 255, mid = 255;
    for (; b < 32; b++) {
        c += h[b];
        if (lo == 255 && c > npairs / 100) lo = b;
        if (c >= npairs / 2) { mid = b; break; }
    }
    if (mid == 255) return DIGIT_FLAT; /* no samples */
    digit_info.ypos = p;
    digit_info.ink = (uint8_t)(lo * 8 + 4);
    digit_info.paper = (uint8_t)(mid * 8 + 4);
    if (digit_info.paper - digit_info.ink < DIGIT_MIN_RANGE) return DIGIT_FLAT;
    scale = (uint16_t)(255u * 256u / (unsigned)(digit_info.paper - digit_info.ink));
    ylim = digit_info.paper;
    while (ylim > 0 && (((uint32_t)(digit_info.paper - ylim) * scale) >> 8) < DIGIT_THRESHOLD) ylim--;
    return DIGIT_OK;
}

static uint8_t ink(uint8_t y)
{
    if (y > ylim) return 0; /* paper: most pixels */
    uint32_t v = ((uint32_t)(digit_info.paper - y) * scale) >> 8;
    return v > 255 ? 255 : (uint8_t)v;
}

/* ---- pass 2: moments ---- */

void digit_moments_begin(void)
{
    s = sx = sy = 0;
    digit_info.x0 = digit_info.y0 = 255;
    digit_info.x1 = digit_info.y1 = 0;
}

void digit_moments_row(const uint8_t *y, int r)
{
    uint32_t rs = 0;
    for (uint8_t x = 0; x < DIGIT_ROI; x++) {
        uint8_t v = ink(y[x]);
        if (!v) continue;
        rs += v;
        sx += (uint32_t)x * v;
        if (x < digit_info.x0) digit_info.x0 = x;
        if (x > digit_info.x1) digit_info.x1 = x;
    }
    if (!rs) return;
    s += rs;
    sy += (uint32_t)r * rs;
    if (digit_info.y0 == 255) digit_info.y0 = (uint8_t)r;
    digit_info.y1 = (uint8_t)r;
}

/* ceil(a / b), b > 0 */
static int16_t ceil_div(int64_t a, int64_t b)
{
    int64_t q = a / b;
    if (q * b < a) q++;
    return (int16_t)q;
}

/* The first camera pixel of each input pixel k = 0..28 along one axis: the pixel centres x +
 * 1/2 that land in [k, k+1) when the centre of mass (m / s, in pixel indices) goes to 14 + 1/2
 * (MNIST: 14 as an index) and len camera pixels to BOX input pixels. */
static void bounds(int16_t *b, uint32_t mom, uint16_t len)
{
    for (int8_t k = 0; k <= SIZE; k++)
        b[k] = ceil_div(2 * BOX * (int64_t)mom + (int64_t)(2 * k - 2 * 14 - 1) * len * s,
                        2 * BOX * (int64_t)s);
}

int digit_moments_end(void)
{
    if (!s) return DIGIT_EMPTY;
    uint16_t w = digit_info.x1 - digit_info.x0 + 1, h = digit_info.y1 - digit_info.y0 + 1;
    uint16_t len = w > h ? w : h;
    if (len < DIGIT_MIN_SIZE) return DIGIT_EMPTY;
    if (len < BOX) len = BOX; /* small digits stay small: no camera pixel spans two input pixels */
    bounds(m.fd.bx, sx, len);
    bounds(m.fd.by, sy, len);
    return DIGIT_OK;
}

/* ---- pass 3: feed ---- */

void digit_feed_begin(int16_t *out)
{
    net_out = out;
    oy = 0;
    memset(m.fd.acc, 0, sizeof m.fd.acc);
    net_reset();
}

static net_value quant(uint8_t v)
{
    /* round((v / 252.45 + 0.01) * 2^F), exactly: 252.45 * 2000 = 504900 */
    uint32_t q = ((uint32_t)2000 * v * (1u << NET_FRAC) + (uint32_t)5049 * (1u << NET_FRAC) + 252450)
               / 504900;
    const uint32_t max = (1u << (NET_BITS - 1)) - 1;
    return (net_value)(q > max ? max : q);
}

static void emit(void)
{
    net_value q[SIZE];
    uint8_t v[SIZE];
    uint8_t rows = (uint8_t)(m.fd.by[oy + 1] - m.fd.by[oy]);
    const net_value q0 = quant(0);
    for (uint8_t k = 0; k < SIZE; k++) {
        uint16_t n = (uint16_t)(m.fd.bx[k + 1] - m.fd.bx[k]) * rows; /* pixels outside the region: 0 */
        v[k] = m.fd.acc[k] ? (uint8_t)((m.fd.acc[k] + n / 2) / n) : 0;
        q[k] = v[k] ? quant(v[k]) : q0; /* the background: most pixels */
        m.fd.acc[k] = 0;
    }
    if (digit_preview) digit_preview(v, oy);
    net_row(q, net_out);
    oy++;
}

void digit_feed_row(const uint8_t *y, int r)
{
    while (oy < SIZE && r >= m.fd.by[oy + 1]) emit();
    if (oy == SIZE || r < m.fd.by[oy]) return;
    uint8_t k = 0;
    int16_t x = m.fd.bx[0] > 0 ? m.fd.bx[0] : 0;
    for (; x < DIGIT_ROI; x++) {
        while (x >= m.fd.bx[k + 1])
            if (++k == SIZE) return;
        m.fd.acc[k] += ink(y[x]);
    }
}

void digit_feed_end(void)
{
    while (oy < SIZE) emit();
}
