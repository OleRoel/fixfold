/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * frame.c - see frame.h.
 */
#include "frame.h"

uint8_t frame_roi[DIGIT_ROI][DIGIT_ROI];

int frame_side(int w, int h, int zoom)
{
    int most = (w < h ? w : h) / DIGIT_ROI;
    int f = zoom ? zoom : most;
    return f >= 1 && f <= most ? f * DIGIT_ROI : 0;
}

int frame_region(const uint8_t *yuyv, int w, int h, int stride, int zoom)
{
    int f = frame_side(w, h, zoom) / DIGIT_ROI; /* camera pixels per region pixel, each way */
    if (f < 1) return 0;
    int x0 = (w - f * DIGIT_ROI) / 2, y0 = (h - f * DIGIT_ROI) / 2;
    uint32_t sum[DIGIT_ROI];
    for (int r = 0; r < DIGIT_ROI; r++) {
        for (int c = 0; c < DIGIT_ROI; c++) sum[c] = 0;
        for (int dy = 0; dy < f; dy++) {
            const uint8_t *row = yuyv + (long)(y0 + r * f + dy) * stride + 2 * x0;
            for (int c = 0; c < DIGIT_ROI; c++)
                for (int dx = 0; dx < f; dx++) sum[c] += row[2 * (c * f + dx)]; /* Y: every other byte */
        }
        for (int c = 0; c < DIGIT_ROI; c++) frame_roi[r][c] = (uint8_t)((sum[c] + f * f / 2) / (f * f));
    }
    return 1;
}

int frame_digit(const uint8_t *yuyv, int w, int h, int stride, int zoom, int16_t *out)
{
    if (!frame_region(yuyv, w, h, stride, zoom)) return -1;
    /* pass 1: the Y values with a neutral second byte, so digit.c takes the first as Y */
    digit_levels_begin();
    for (int r = 0; r < DIGIT_ROI; r++)
        for (int c = 0; c < DIGIT_ROI; c++) digit_levels_pair(frame_roi[r][c], 128);
    int st = digit_levels_end();
    if (st != DIGIT_OK) return st;
    digit_moments_begin();
    for (int r = 0; r < DIGIT_ROI; r++) digit_moments_row(frame_roi[r], r);
    st = digit_moments_end();
    if (st != DIGIT_OK) return st;
    digit_feed_begin(out);
    for (int r = 0; r < DIGIT_ROI; r++) digit_feed_row(frame_roi[r], r);
    digit_feed_end();
    return DIGIT_OK;
}
