/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * test_frame.c GOLDEN.txt [OUTDIR] - examples/pi_webcam's frame.c (and digit.c, the streamed
 * network) on synthetic webcam frames.
 *
 * Every MNIST image of GOLDEN.txt is drawn on YUYV frames as a webcam delivers them: 640x480 and
 * 320x240, the digit at several sizes and shifted, on paper that darkens towards the corners,
 * with noise; and on 640x480 with zoom 2 (the middle 192x192), a small digit on a white middle
 * part of the frame with a dark room around it. Checked:
 *   - the network's result (argmax) equals that of the original image through the same network;
 *   - a frame with padding at the end of each row (bytesperline > 2 * width) gives the same
 *     outputs as without;
 *   - an empty page and a speck of dirt are rejected, a frame smaller than the region refused.
 * With OUTDIR: the first image's 640x480 frame as OUTDIR/frame.yuyv and its digit in
 * OUTDIR/frame.digit, for pi_webcam -r. Prints one line; exit status 1 if a check fails.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "frame.h"

#define MAXW 640
#define MAXH 480
#define PAD 64

static uint8_t frame[MAXH * (2 * MAXW + PAD)];
static uint32_t seed = 1;

static int noise(int amp)
{
    seed = seed * 1103515245u + 12345u;
    return (int)((seed >> 16) % (2u * amp + 1)) - amp;
}

static uint8_t clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

/* ink[28][28] (0..255) enlarged sc times, its top left corner at (left, top); w x h, stride */
static void draw(const uint8_t ink[28][28], double sc, int left, int top, int w, int h, int stride)
{
    memset(frame, 0, sizeof frame);
    double r2 = (w * w + h * h) / 4.0; /* the corners: 30 grey levels darker */
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double paper = 205 - 30 * ((x - w / 2.0) * (x - w / 2.0) + (y - h / 2.0) * (y - h / 2.0)) / r2;
            double u = (x - left + 0.5) / sc - 0.5, v = (y - top + 0.5) / sc - 0.5, a = 0;
            int iu = (int)floor(u), iv = (int)floor(v);
            double fu = u - iu, fv = v - iv;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    int px = iu + dx, py = iv + dy;
                    if (px >= 0 && px < 28 && py >= 0 && py < 28)
                        a += ink[py][px] * (dx ? fu : 1 - fu) * (dy ? fv : 1 - fv);
                }
            uint8_t *p = frame + (long)y * stride + 2 * x;
            p[0] = clamp8((int)lround(paper - a * (paper - 45) / 255) + noise(6));
            p[1] = clamp8(128 + noise(3));
        }
}

int main(int argc, char **argv)
{
    if (argc != 2 && argc != 3) { fprintf(stderr, "usage: test_frame GOLDEN.txt [OUTDIR]\n"); return 2; }
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    int frac = 8, n = 0, same = 0, frames = 0, padded_same = 0, rejected = 0, zoom_room = 0;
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

        uint8_t ink[28][28];
        int16_t ref[NET_OUTPUTS], out[NET_OUTPUTS], out2[NET_OUTPUTS];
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

        int k = n++;
        /* 640x480: the digit 10, 12 or 14 times enlarged (the region: the middle 480x480) */
        static const double scales[] = {10, 12, 14};
        for (int s = 0; s < 3; s++) {
            double sc = scales[s];
            int left = (MAXW - (int)(28 * sc)) / 2 + (k * 13 + s * 7) % 41 - 20;
            int top = (MAXH - (int)(28 * sc)) / 2 + (k * 7 + s * 11) % 31 - 15;
            uint32_t seed0 = seed;
            draw(ink, sc, left, top, MAXW, MAXH, 2 * MAXW);
            int st = frame_digit(frame, MAXW, MAXH, 2 * MAXW, 0, out);
            frames++;
            if (st == DIGIT_OK && net_argmax(out) == net_argmax(ref)) same++;
            else printf("image %d, 640x480 at %gx: %s\n", k, sc, st == DIGIT_OK ? "another digit" : "rejected");
            if (argc == 3 && k == 0 && s == 0 && st == DIGIT_OK) {
                char path[512];
                snprintf(path, sizeof path, "%s/frame.yuyv", argv[2]);
                FILE *o = fopen(path, "wb");
                if (!o || fwrite(frame, 1, 2 * MAXW * MAXH, o) != 2 * MAXW * MAXH || fclose(o)) { perror(path); return 2; }
                snprintf(path, sizeof path, "%s/frame.digit", argv[2]);
                if (!(o = fopen(path, "w")) || fprintf(o, "%d\n", net_argmax(out)) < 0 || fclose(o)) { perror(path); return 2; }
            }
            if (s == 1) { /* the same picture (the same noise) with padded rows */
                seed = seed0;
                draw(ink, sc, left, top, MAXW, MAXH, 2 * MAXW + PAD);
                frame_digit(frame, MAXW, MAXH, 2 * MAXW + PAD, 0, out2);
                padded_same += !memcmp(out, out2, sizeof out);
            }
        }
        /* 320x240, 6 times enlarged */
        draw(ink, 6, 160 - 84 + k % 9 - 4, 120 - 84 + k % 7 - 3, 320, 240, 640);
        int st = frame_digit(frame, 320, 240, 640, 0, out);
        frames++;
        if (st == DIGIT_OK && net_argmax(out) == net_argmax(ref)) same++;
        else printf("image %d, 320x240: %s\n", k, st == DIGIT_OK ? "another digit" : "rejected");
        /* zoom 2: the digit 5 times enlarged in the middle, a phone screen (white, 220x220) in a
         * dark room: only the screen is in the region */
        draw(ink, 5, 320 - 70 + k % 7 - 3, 240 - 70 + k % 5 - 2, MAXW, MAXH, 2 * MAXW);
        for (int y = 0; y < MAXH; y++)
            for (int x = 0; x < MAXW; x++)
                if (x < 320 - 110 || x >= 320 + 110 || y < 240 - 110 || y >= 240 + 110)
                    frame[(long)y * 2 * MAXW + 2 * x] = (uint8_t)(40 + (x * 7 + y * 3) % 50);
        st = frame_digit(frame, MAXW, MAXH, 2 * MAXW, 2, out);
        frames++;
        if (st == DIGIT_OK && net_argmax(out) == net_argmax(ref)) same++;
        else printf("image %d, zoom 2: %s\n", k, st == DIGIT_OK ? "another digit" : "rejected");
        if (k == 0) /* the same frame without zoom: the room is in the region */
            zoom_room = frame_digit(frame, MAXW, MAXH, 2 * MAXW, 0, out) != DIGIT_OK ||
                        net_argmax(out) != net_argmax(ref);
    }
    fclose(f);

    static const uint8_t blank[28][28];
    int16_t out[NET_OUTPUTS];
    draw(blank, 10, 0, 0, MAXW, MAXH, 2 * MAXW);
    rejected += frame_digit(frame, MAXW, MAXH, 2 * MAXW, 0, out) != DIGIT_OK;
    uint8_t speck[28][28] = {{0}};
    speck[14][14] = 255;
    draw(speck, 4, 300, 220, MAXW, MAXH, 2 * MAXW);
    rejected += frame_digit(frame, MAXW, MAXH, 2 * MAXW, 0, out) != DIGIT_OK;
    int small = frame_digit(frame, 64, 48, 128, 0, out) == -1 && frame_digit(frame, MAXW, MAXH, 2 * MAXW, 6, out) == -1;

    int ok = n > 0 && same == frames && padded_same == n && rejected == 2 && small;
    printf("pi_webcam frame.c: %d MNIST images on %d webcam frames (640x480 at 3 sizes, 320x240, zoom 2): argmax "
           "as the original %d/%d; padded rows same outputs %d/%d; empty page and speck rejected %d/2, "
           "small frame / too large zoom refused %s; image 0 with the room in the region (no zoom): %s%s\n",
           n, frames, same, frames, padded_same, n, rejected, small ? "yes" : "no",
           zoom_room ? "wrong, as on the bench" : "still right", ok ? "" : "  FAIL");
    return !ok;
}
