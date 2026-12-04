/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * test_digit.c GOLDEN.txt - examples/uno_camera's digit.c on synthetic camera frames.
 *
 * Every MNIST image of GOLDEN.txt (inputs in 0..1.02) is drawn on a camera frame as the sketch
 * reads it from the FIFO: 160x120 YUV 4:2:2 (YUYV and UYVY in turn), the digit enlarged 2 or 3
 * times (bilinear), shifted, on paper that darkens towards the corners, with noise. The three
 * passes of the sketch then make the network's input and run the streamed network (net.c of
 * `fixfold c --stream`, as on the Uno). Checked:
 *   - the Y byte is found in every frame;
 *   - the network's result (argmax) equals that of the original image through the same network;
 *   - the 28x28 input is close to the original (mean absolute difference of the ink, 0..255);
 *   - an empty page and one with a speck of dirt are rejected.
 * With OUTDIR: the frames of the first two images (YUYV, UYVY) as OUTDIR/frame_K.bin and what the
 * sketch should print for them as OUTDIR/expect_K.txt (the preview, the result line up to the
 * ink level), for sim_camera.c.
 * Prints one line; exit status 1 if a check fails.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "digit.h"

#define W 160
#define H 120
#define X0 ((W - DIGIT_ROI) / 2)
#define Y0 ((H - DIGIT_ROI) / 2)

static uint8_t frame[H][W][2];
static uint8_t got[28][28];
static uint32_t seed = 1;

static int noise(int amp) /* -amp..amp */
{
    seed = seed * 1103515245u + 12345u;
    return (int)((seed >> 16) % (2u * amp + 1)) - amp;
}

static uint8_t clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

/* ink[28][28] (0..255) at scale sc, its top left corner at (left, top) of the frame */
static void draw(const uint8_t ink[28][28], double sc, int left, int top, int ypos)
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            double paper = 205 - ((x - 80) * (x - 80) + (y - 60) * (y - 60)) / 200.0;
            double u = (x - left + 0.5) / sc - 0.5, v = (y - top + 0.5) / sc - 0.5, a = 0;
            int iu = (int)floor(u), iv = (int)floor(v);
            double fu = u - iu, fv = v - iv;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    int px = iu + dx, py = iv + dy;
                    if (px >= 0 && px < 28 && py >= 0 && py < 28)
                        a += ink[py][px] * (dx ? fu : 1 - fu) * (dy ? fv : 1 - fv);
                }
            uint8_t yv = clamp8((int)lround(paper - a * (paper - 45) / 255) + noise(4));
            uint8_t c = clamp8(128 + noise(3)); /* U or V of a grey page */
            frame[y][x][ypos] = yv;
            frame[y][x][!ypos] = c;
        }
}

static void keep(const uint8_t *ink, int r) { memcpy(got[r], ink, 28); }

/* Serial.print(x, 1) of the Arduino core (Print::printFloat: + 0.05, then truncated) */
static void ard1(FILE *f, float x)
{
    if (x < 0) { fputc('-', f); x = -x; }
    x += 0.05f;
    unsigned long ip = (unsigned long)x;
    float rem = x - (float)ip;
    fprintf(f, "%lu.%d", ip, (int)(rem * 10.0f));
}

/* What the sketch prints for the outputs out (and the preview in got) */
static void expect(const char *dir, int k, const int16_t *out)
{
    char path[512];
    snprintf(path, sizeof path, "%s/frame_%d.bin", dir, k);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(frame, 1, sizeof frame, f) != sizeof frame) { perror(path); exit(2); }
    fclose(f);
    snprintf(path, sizeof path, "%s/expect_%d.txt", dir, k);
    if (!(f = fopen(path, "w"))) { perror(path); exit(2); }
    static const char shades[] = " .:-=+*#%@";
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) fputc(shades[got[r][c] * 10 / 256], f);
        fputc('\n', f);
    }
    int best = net_argmax(out), second = best ? 0 : 1;
    for (int i = 0; i < NET_OUTPUTS; i++)
        if (i != best && out[i] > out[second]) second = i;
    fprintf(f, "%d%s(score ", best, out[best] - out[second] < (int)(2.5 * (1 << NET_FRAC)) ? "? " : "  ");
    ard1(f, out[best] / (float)(1 << NET_FRAC));
    fprintf(f, ", then %d: ", second);
    ard1(f, out[second] / (float)(1 << NET_FRAC));
    fprintf(f, "; paper %d, ink %d\n", digit_info.paper, digit_info.ink);
    fclose(f);
}

/* The sketch's three passes on the frame; DIGIT_OK and the outputs, or the status. */
static int classify(int16_t *out)
{
    uint8_t row[DIGIT_ROI];
    digit_levels_begin();
    for (int r = 0; r < DIGIT_ROI; r += 2) /* as the sketch: every second pixel and row */
        for (int x = 0; x < DIGIT_ROI; x += 2)
            digit_levels_pair(frame[Y0 + r][X0 + x][0], frame[Y0 + r][X0 + x][1]);
    int st = digit_levels_end();
    if (st != DIGIT_OK) return st;
    digit_moments_begin();
    for (int r = 0; r < DIGIT_ROI; r++) {
        for (int x = 0; x < DIGIT_ROI; x++) row[x] = frame[Y0 + r][X0 + x][digit_info.ypos];
        digit_moments_row(row, r);
    }
    st = digit_moments_end();
    if (st != DIGIT_OK) return st;
    digit_preview = keep;
    digit_feed_begin(out);
    for (int r = 0; r < DIGIT_ROI; r++) {
        for (int x = 0; x < DIGIT_ROI; x++) row[x] = frame[Y0 + r][X0 + x][digit_info.ypos];
        digit_feed_row(row, r);
    }
    digit_feed_end();
    return DIGIT_OK;
}

int main(int argc, char **argv)
{
    if (argc != 2 && argc != 3) { fprintf(stderr, "usage: test_digit GOLDEN.txt [OUTDIR]\n"); return 2; }
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    int frac = 8, n = 0, ypos_ok = 0, same = 0, rejected = 0, worst_i = 0;
    double diff_sum = 0, worst = 0, shift_sum = 0;
    char word[16];
    while (fscanf(f, "%15s", word) == 1) {
        if (!strcmp(word, "frac")) { if (fscanf(f, "%d", &frac) != 1) return 2; continue; }
        if (strcmp(word, "in")) { int c; while ((c = fgetc(f)) != '\n' && c != EOF); continue; }
        long x[784];
        int image = 1, inked = 0;
        for (int i = 0; i < 784; i++) {
            if (fscanf(f, "%ld", &x[i]) != 1) return 2;
            if (x[i] < 0 || x[i] > (long)(1.03 * (1 << frac))) image = 0;
            inked |= x[i] > (1 << frac) / 2;
        }
        if (!image || !inked) continue;

        /* the original: its ink, and the network's result on its own Q input */
        uint8_t ink[28][28];
        int16_t ref[NET_OUTPUTS], out[NET_OUTPUTS];
        net_reset();
        for (int r = 0; r < 28; r++) {
            net_value q[28];
            for (int c = 0; c < 28; c++) {
                double xv = x[r * 28 + c] / (double)(1 << frac);
                ink[r][c] = clamp8((int)lround((xv - 0.01) * 252.45));
                long qv = lround(xv * (1 << NET_FRAC));
                q[c] = (net_value)(qv > (1 << (NET_BITS - 1)) - 1 ? (1 << (NET_BITS - 1)) - 1 : qv);
            }
            net_row(q, ref);
        }

        /* on a camera frame */
        int k = n++, ypos = k % 2;
        double sc = k % 3 == 2 ? 2.0 : 3.0;
        int left = (W - (int)(28 * sc)) / 2 + (k * 7) % 11 - 5, top = (H - (int)(28 * sc)) / 2 + (k * 5) % 9 - 4;
        draw(ink, sc, left, top, ypos);
        int st = classify(out);
        if (st != DIGIT_OK) { printf("image %d: rejected (%d)\n", k, st); continue; }
        if (argc == 3 && k < 2) expect(argv[2], k, out);
        ypos_ok += digit_info.ypos == ypos;
        same += net_argmax(out) == net_argmax(ref);
        double d = 0;
        for (int r = 0; r < 28; r++)
            for (int c = 0; c < 28; c++) d += abs(got[r][c] - ink[r][c]);
        d /= 784;
        diff_sum += d;
        for (int r = 0; r < 28; r++) /* the yardstick: the original, one pixel to the right */
            for (int c = 0; c < 28; c++) shift_sum += abs((c ? ink[r][c - 1] : 0) - ink[r][c]) / 784.0;
        if (d > worst) { worst = d; worst_i = k; }
        if (net_argmax(out) != net_argmax(ref))
            printf("image %d: %d from the camera, %d from the original\n", k, net_argmax(out), net_argmax(ref));
    }
    fclose(f);

    /* an empty page; a speck of dirt */
    static const uint8_t blank[28][28];
    int16_t out[NET_OUTPUTS];
    draw(blank, 3.0, 0, 0, 0);
    rejected += classify(out) != DIGIT_OK;
    uint8_t speck[28][28] = {{0}};
    speck[14][14] = 255;
    draw(speck, 1.5, 70, 50, 1);
    rejected += classify(out) != DIGIT_OK;

    /* the input may differ from the original by sub-pixel shifts and the camera's blur, but by
     * less than the original moved by one whole pixel */
    double shifted = n ? shift_sum / n : 0;
    int ok = n > 0 && ypos_ok == n && same == n && rejected == 2 && worst < shifted;
    printf("uno_camera digit.c: %d MNIST images on camera frames: Y byte found %d/%d, argmax as the "
           "original %d/%d, input vs original %.1f of 255 (worst %.1f, image %d; the original "
           "shifted by a pixel: %.1f); empty page and speck rejected %d/2%s\n",
           n, ypos_ok, n, same, n, n ? diff_sum / n : 0, worst, worst_i, shifted, rejected,
           ok ? "" : "  FAIL");
    return !ok;
}
