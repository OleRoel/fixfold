/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * pi_webcam - handwritten digits through a USB webcam (V4L2, Linux: a Raspberry Pi or a PC),
 * classified by fixfold's MNIST CNN in 8 bits: the same image preparation (digit.c) and the same
 * generated network (net.c of `fixfold c --stream`) as examples/uno_camera on an Arduino Uno.
 *
 *   pi_webcam [-d DEVICE] [-s WxH] [-z F] [-p] [-a] [-v FILE] [-w FILE]   from the camera, until Ctrl-C
 *   pi_webcam -r FILE [-s WxH] [-z F] [-p]                one recorded frame
 *
 *   -d  the camera (default /dev/video0)
 *   -s  the frame size asked for (default 640x480); the camera may pick another
 *   -z  zoom: the region the digit is looked for in is the frame's middle F*96 x F*96 pixels
 *       (F = 1: the smallest; default: the largest square that fits, 480x480 of 640x480)
 *   -p  print the network's 28x28 input with each result
 *   -a  print every frame (default: when the result changes)
 *   -v  after every frame, the region the digit is looked for in (96x96 grey) as a PGM image
 *       to FILE (written beside it and renamed: readers never see half a file)
 *   -w  write the next frame, raw YUYV, to FILE (and exit)
 *   -r  classify a frame written by -w (with the -s it was written at)
 *
 * The camera must offer YUYV (YUV 4:2:2) at the size; most USB webcams do, up to 640x480.
 * See README.md.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "frame.h"
#include "net.h"

#define NBUF 4
#define MIN_MARGIN ((int)(2.5 * (1 << NET_FRAC))) /* lead over the second best, as on the Uno */

static volatile sig_atomic_t stop;
static const char *view_path;
static int zoom;
static int show_input;

static void on_signal(int sig)
{
    (void)sig;
    stop = 1;
}

static int xioctl(int fd, unsigned long req, void *arg)
{
    int r;
    do r = ioctl(fd, req, arg);
    while (r < 0 && errno == EINTR);
    return r;
}

static void preview(const uint8_t *ink, int r)
{
    (void)r;
    static const char shades[] = " .:-=+*#%@";
    for (int c = 0; c < 28; c++) putchar(shades[ink[c] * 10 / 256]);
    putchar('\n');
}

static double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

/* frame_roi as a PGM image to view_path */
static void write_view(void)
{
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", view_path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    fprintf(f, "P5\n%d %d\n255\n", DIGIT_ROI, DIGIT_ROI);
    int ok = fwrite(frame_roi, 1, sizeof frame_roi, f) == sizeof frame_roi;
    if (fclose(f) == 0 && ok) rename(tmp, view_path);
}

/* Classifies one frame and prints the result (always, or when it differs from the last one).
 * Returns the line's key: the digit, 10 + status, or -1. */
static int report(const uint8_t *yuyv, int w, int h, int stride, int all, int last)
{
    int16_t out[NET_OUTPUTS];
    digit_preview = show_input ? preview : NULL;
    double t0 = now_us();
    int st = frame_digit(yuyv, w, h, stride, zoom, out);
    double us = now_us() - t0;
    if (view_path && st != -1) write_view();
    if (st != DIGIT_OK) {
        int key = 10 + st;
        if (all || key != last)
            printf("%s\n", st == DIGIT_FLAT ? "-  (empty page: no contrast)" : st == DIGIT_EMPTY ? "-  (no digit)"
                                                                                  : "-  (frame too small)");
        fflush(stdout);
        return key;
    }
    int best = net_argmax(out), second = best ? 0 : 1;
    for (int i = 0; i < NET_OUTPUTS; i++)
        if (i != best && out[i] > out[second]) second = i;
    int unsure = out[best] - out[second] < MIN_MARGIN;
    int key = unsure ? 20 + best : best;
    if (all || key != last || show_input)
        printf("%d%s(score %.1f, then %d: %.1f; paper %d, ink %d; %.0f us)\n", best, unsure ? "? " : "  ",
               out[best] / (double)(1 << NET_FRAC), second, out[second] / (double)(1 << NET_FRAC),
               digit_info.paper, digit_info.ink, us);
    fflush(stdout);
    return key;
}

static int from_file(const char *path, int w, int h)
{
    size_t n = (size_t)w * h * 2;
    uint8_t *buf = malloc(n);
    FILE *f = fopen(path, "rb");
    if (!buf || !f || fread(buf, 1, n, f) != n) {
        fprintf(stderr, "%s: cannot read a %dx%d YUYV frame (%zu bytes)\n", path, w, h, n);
        return 1;
    }
    fclose(f);
    report(buf, w, h, 2 * w, 1, -1);
    free(buf);
    return 0;
}

static void usage(void)
{
    fprintf(stderr, "usage: pi_webcam [-d DEVICE] [-s WxH] [-z F] [-p] [-a] [-v FILE] [-w FILE]\n"
                    "       pi_webcam -r FILE [-s WxH] [-z F] [-p]\n");
    exit(2);
}

int main(int argc, char **argv)
{
    const char *dev = "/dev/video0", *record = NULL, *replay = NULL;
    int w = 640, h = 480, all = 0, c;
    while ((c = getopt(argc, argv, "d:s:z:pav:w:r:")) != -1) {
        switch (c) {
        case 'd': dev = optarg; break;
        case 's': if (sscanf(optarg, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) usage(); break;
        case 'z': zoom = atoi(optarg); if (zoom < 1) usage(); break;
        case 'p': show_input = 1; break;
        case 'a': all = 1; break;
        case 'v': view_path = optarg; break;
        case 'w': record = optarg; break;
        case 'r': replay = optarg; break;
        default: usage();
        }
    }
    if (optind != argc) usage();
    if (replay) return from_file(replay, w, h);

    int fd = open(dev, O_RDWR | O_NONBLOCK);
    if (fd < 0) { perror(dev); return 1; }
    struct v4l2_capability cap = {0};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0 || !(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE) ||
        !(cap.capabilities & V4L2_CAP_STREAMING)) {
        fprintf(stderr, "%s: not a camera with streaming capture (on a PC, try the other /dev/video*)\n", dev);
        return 1;
    }
    struct v4l2_format fmt = {0};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = (unsigned)w;
    fmt.fmt.pix.height = (unsigned)h;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0 || fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
        fprintf(stderr, "%s: no YUYV at %dx%d (v4l2-ctl --list-formats-ext lists what it has)\n", dev, w, h);
        return 1;
    }
    w = (int)fmt.fmt.pix.width;
    h = (int)fmt.fmt.pix.height;
    if (!frame_side(w, h, zoom)) {
        fprintf(stderr, "%s: a %dx%d region does not fit into %dx%d (-z %d)\n", dev, zoom * DIGIT_ROI,
                zoom * DIGIT_ROI, w, h, zoom);
        return 1;
    }
    int stride = (int)fmt.fmt.pix.bytesperline;
    if (stride < 2 * w) stride = 2 * w;

    struct v4l2_requestbuffers req = {0};
    req.count = NBUF;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) { perror("VIDIOC_REQBUFS"); return 1; }
    void *mem[NBUF];
    size_t len[NBUF];
    for (unsigned i = 0; i < req.count && i < NBUF; i++) {
        struct v4l2_buffer b = {0};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &b) < 0) { perror("VIDIOC_QUERYBUF"); return 1; }
        len[i] = b.length;
        mem[i] = mmap(NULL, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
        if (mem[i] == MAP_FAILED) { perror("mmap"); return 1; }
        if (xioctl(fd, VIDIOC_QBUF, &b) < 0) { perror("VIDIOC_QBUF"); return 1; }
    }
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) { perror("VIDIOC_STREAMON"); return 1; }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    fprintf(stderr, "%s: %dx%d YUYV, the middle %dx%d square; network hash 0x%08x%s\n", dev, w, h,
            frame_side(w, h, zoom), frame_side(w, h, zoom), NET_HASH,
            record ? "" : "; Ctrl-C ends");

    int last = -1, frames = 0, ret = 0;
    double t0 = now_us();
    while (!stop) {
        struct pollfd p = {fd, POLLIN, 0};
        int r = poll(&p, 1, 2000);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { fprintf(stderr, "%s: no frame for 2 s\n", dev); ret = 1; break; }
        struct v4l2_buffer b = {0};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) {
            if (errno == EAGAIN) continue;
            perror("VIDIOC_DQBUF");
            ret = 1;
            break;
        }
        const uint8_t *yuyv = mem[b.index];
        if (b.bytesused < (unsigned)(stride * (h - 1) + 2 * w)) {
            xioctl(fd, VIDIOC_QBUF, &b); /* a short frame: skip it */
            continue;
        }
        frames++;
        if (record) {
            if (frames < 10) { xioctl(fd, VIDIOC_QBUF, &b); continue; } /* let the exposure settle */
            FILE *f = fopen(record, "wb");
            for (int y = 0; f && y < h; y++) fwrite(yuyv + (long)y * stride, 1, 2 * (size_t)w, f);
            if (!f || fclose(f)) { perror(record); ret = 1; }
            else fprintf(stderr, "wrote %s (%dx%d YUYV; pi_webcam -r %s -s %dx%d)\n", record, w, h, record, w, h);
            break;
        }
        last = report(yuyv, w, h, stride, all, last);
        if (xioctl(fd, VIDIOC_QBUF, &b) < 0) { perror("VIDIOC_QBUF"); ret = 1; break; }
    }
    double secs = (now_us() - t0) / 1e6;
    xioctl(fd, VIDIOC_STREAMOFF, &type);
    for (unsigned i = 0; i < req.count && i < NBUF; i++) munmap(mem[i], len[i]);
    close(fd);
    if (!record && frames) fprintf(stderr, "%d frames in %.1f s (%.1f per second)\n", frames, secs, frames / secs);
    return ret;
}
