/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * frame.h - the digit in a camera frame (YUYV, any size): the frame's middle square averaged
 * down to DIGIT_ROI x DIGIT_ROI and given to digit.c (examples/uno_camera), which prepares it as
 * MNIST's digits are and runs the streamed network: the same code and network as on the Uno.
 */
#ifndef FRAME_H_INCLUDED
#define FRAME_H_INCLUDED

#include <stdint.h>
#include "digit.h"

/* The region: frame_region's last result (Y, 0..255). */
extern uint8_t frame_roi[DIGIT_ROI][DIGIT_ROI];

/* The middle square of a YUYV frame (w x h pixels, stride bytes per row) into frame_roi, each
 * region pixel the mean of zoom x zoom camera pixels: the square's side is zoom * DIGIT_ROI.
 * zoom 0: the largest that fits. 0 if the square does not fit into the frame. */
int frame_region(const uint8_t *yuyv, int w, int h, int stride, int zoom);

/* The side of the square frame_region takes, in camera pixels (0: does not fit). */
int frame_side(int w, int h, int zoom);

/* frame_region, then digit.c's three passes and the network: DIGIT_OK with the network's
 * outputs in out, or DIGIT_FLAT / DIGIT_EMPTY; -1 if the square does not fit. */
int frame_digit(const uint8_t *yuyv, int w, int h, int stride, int zoom, int16_t *out);

#endif
