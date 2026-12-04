/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * digit.h - a handwritten digit from camera rows, prepared as MNIST's digits are, and streamed
 * into a fixfold network (net_row of `fixfold c --stream`).
 *
 * The camera frame is read three times, row by row (a FIFO such as the AL422B can be read again
 * as often as needed), because the image never fits into RAM:
 *
 *   1. levels:  a histogram of the region of interest (a sample of it) gives the paper's grey
 *               (the median) and the ink's (the darkest 1 %); also which byte of a YUV 4:2:2
 *               pair is Y.
 *   2. moments: ink = the paper's grey minus the pixel's, stretched to 0..255, below a threshold
 *               0; its centre of mass and bounding box.
 *   3. feed:    the 28x28 network input, as MNIST: the bounding box's longer side scaled to 20
 *               pixels (area averaging), the centre of mass at the image's centre; each finished
 *               row goes to net_row in the network's input format (MNIST's x = v / 252.45 + 0.01).
 *
 * Only integer arithmetic: the same result on a PC as on an 8-bit AVR. About 260 bytes of RAM.
 */
#ifndef DIGIT_H_INCLUDED
#define DIGIT_H_INCLUDED

#include <stdint.h>
#include "net.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The region of interest: DIGIT_ROI x DIGIT_ROI camera pixels (the caller picks where). */
#ifndef DIGIT_ROI
#define DIGIT_ROI 96
#endif
/* Ink below this (0..255) counts as paper; SiliconBrain's camera uses 64 too. */
#ifndef DIGIT_THRESHOLD
#define DIGIT_THRESHOLD 64
#endif
/* Less difference between paper and ink than this (grey levels) is an empty page. */
#ifndef DIGIT_MIN_RANGE
#define DIGIT_MIN_RANGE 40
#endif
/* A bounding box with a longer side under this many camera pixels is no digit (noise). */
#ifndef DIGIT_MIN_SIZE
#define DIGIT_MIN_SIZE 6
#endif

enum { DIGIT_OK = 0, DIGIT_FLAT = 1, DIGIT_EMPTY = 2 };

struct digit_info {
    uint8_t ypos;           /* 0: Y is the first byte of a pair (YUYV), 1: the second (UYVY) */
    uint8_t ink, paper;     /* grey levels (pass 1) */
    uint8_t x0, y0, x1, y1; /* bounding box of the ink in the region (pass 2) */
};
extern struct digit_info digit_info;

/* Pass 1: pixel pairs of the region (two bytes of YUV 4:2:2, as read): all, or an even sample
 * (the sketch: every second one of every second row), at most 65535. */
void digit_levels_begin(void);
void digit_levels_pair(uint8_t b0, uint8_t b1);
int digit_levels_end(void); /* DIGIT_OK or DIGIT_FLAT */

/* Pass 2: the region's rows (y: DIGIT_ROI Y values, r: 0..DIGIT_ROI-1). */
void digit_moments_begin(void);
void digit_moments_row(const uint8_t *y, int r);
int digit_moments_end(void); /* DIGIT_OK or DIGIT_EMPTY */

/* Pass 3: the region's rows again; net_row is called whenever an input row is complete. After
 * digit_feed_end, out holds the network's NET_OUTPUTS outputs. */
void digit_feed_begin(int16_t *out);
void digit_feed_row(const uint8_t *y, int r);
void digit_feed_end(void);

/* If set, called with each row of the network's input as ink (0..255), row r = 0..27. */
extern void (*digit_preview)(const uint8_t *ink, int r);

#ifdef __cplusplus
}
#endif

#endif /* DIGIT_H_INCLUDED */
