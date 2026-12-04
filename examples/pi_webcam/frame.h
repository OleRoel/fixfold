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

/* The middle square of a YUYV frame (w x h pixels, stride bytes per row) into frame_roi: its
 * side the largest multiple of DIGIT_ROI that fits, each region pixel the mean of a square of
 * camera pixels. 0 if the frame is smaller than DIGIT_ROI. */
int frame_region(const uint8_t *yuyv, int w, int h, int stride);

/* frame_region, then digit.c's three passes and the network: DIGIT_OK with the network's
 * outputs in out, or DIGIT_FLAT / DIGIT_EMPTY; -1 if the frame is too small. */
int frame_digit(const uint8_t *yuyv, int w, int h, int stride, int16_t *out);

#endif
