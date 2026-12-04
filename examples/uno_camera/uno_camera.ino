/*
 * SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
 *
 * uno_camera - an Arduino Uno reads handwritten digits through an OV7670 camera with an AL422B
 * FIFO and classifies them with fixfold's MNIST CNN (8 bits, streamed row by row: the network
 * needs about 1 KB of the Uno's 2 KB of RAM). See README.md for the wiring.
 *
 * net.c, net.h and fixfold_ops.h come from fixfold: make uno-camera (or
 *   fixfold c tests/models/mnist_cnn.onnx --bits 8 --frac 4 --stream --out examples/uno_camera).
 *
 * The camera writes one frame (QQVGA, 160x120, YUV 4:2:2) into the FIFO; the Uno reads it three
 * times (digit.h: levels, moments, the network's input) and prints the digit on the serial port
 * (115200 baud). Send p to see the network's 28x28 input, v for a coarse view of the region
 * the digit has to be in.
 */
#include <avr/pgmspace.h>
#include "net.h"
#include "digit.h"

/* ---- wiring (README.md) ----
 * camera D0-D3: A0-A3 (PC0-PC3)      camera D4-D7: D4-D7 (PD4-PD7)
 * VSYNC: D2 (PD2)   WR (write enable): D3 (PD3)   RRST: D8 (PB0)   RCK: D9 (PB1)
 * WRST: D10 (PB2), on modules where it is a pin of its own (else VSYNC resets the FIFO)
 * SIOD: A4 (PC4)    SIOC: A5 (PC5): bit-banged, open drain: never driven high, so the module's
 *                   pull-ups to 3.3 V set the level
 * OE, PWDN: GND     RST: 3.3 V        HREF, STR: not connected
 * Uno -> camera (WR, RRST, RCK, WRST) through voltage dividers to 3.3 V. */
#define VSYNC_BIT 2 /* PIND */
#define WEN_BIT 3   /* PORTD */
#define RRST_BIT 0  /* PORTB */
#define RCK_BIT 1   /* PORTB */
#define WRST_BIT 2  /* PORTB */
#define SDA_BIT 4   /* PORTC */
#define SCL_BIT 5   /* PORTC */

#define FRAME_W 160
#define FRAME_H 120
#define ROI_X0 ((FRAME_W - DIGIT_ROI) / 2) /* the region of interest, in the middle */
#define ROI_Y0 ((FRAME_H - DIGIT_ROI) / 2)

/* A result needs this much lead over the second best (as SiliconBrain's camera: 2.5) */
#define MIN_MARGIN ((int16_t)(2.5 * (1 << NET_FRAC)))

/* ---- SCCB (the camera's I2C) ---- */

static void sccb_line(uint8_t bit, uint8_t high)
{
    if (high) DDRC &= ~_BV(bit); /* released: the pull-up */
    else DDRC |= _BV(bit);       /* PORTC's bit is 0: driven low */
    delayMicroseconds(5);
}

static void sccb_start(void)
{
    sccb_line(SDA_BIT, 1);
    sccb_line(SCL_BIT, 1);
    sccb_line(SDA_BIT, 0);
    sccb_line(SCL_BIT, 0);
}

static void sccb_stop(void)
{
    sccb_line(SDA_BIT, 0);
    sccb_line(SCL_BIT, 1);
    sccb_line(SDA_BIT, 1);
}

/* One byte out; 1 if the camera acknowledged it */
static uint8_t sccb_send(uint8_t b)
{
    for (uint8_t i = 0; i < 8; i++, b <<= 1) {
        sccb_line(SDA_BIT, b & 0x80);
        sccb_line(SCL_BIT, 1);
        sccb_line(SCL_BIT, 0);
    }
    sccb_line(SDA_BIT, 1);
    sccb_line(SCL_BIT, 1);
    uint8_t ack = !(PINC & _BV(SDA_BIT));
    sccb_line(SCL_BIT, 0);
    return ack;
}

static uint8_t sccb_recv(void)
{
    uint8_t b = 0;
    sccb_line(SDA_BIT, 1);
    for (uint8_t i = 0; i < 8; i++) {
        sccb_line(SCL_BIT, 1);
        b = (uint8_t)(b << 1) | !!(PINC & _BV(SDA_BIT));
        sccb_line(SCL_BIT, 0);
    }
    sccb_line(SCL_BIT, 1); /* no acknowledge: the last byte */
    sccb_line(SCL_BIT, 0);
    return b;
}

#define CAM_ADDR 0x42 /* write; 0x43 read (0x21 as a 7-bit I2C address) */

static uint8_t cam_write(uint8_t reg, uint8_t val)
{
    sccb_start();
    uint8_t ok = sccb_send(CAM_ADDR);
    ok &= sccb_send(reg);
    ok &= sccb_send(val);
    sccb_stop();
    return ok;
}

static uint8_t cam_read(uint8_t reg)
{
    sccb_start();
    sccb_send(CAM_ADDR);
    sccb_send(reg);
    sccb_stop();
    sccb_start();
    sccb_send(CAM_ADDR | 1);
    uint8_t v = sccb_recv();
    sccb_stop();
    return v;
}

/* QQVGA YUV 4:2:2 with VSYNC negative: the values of an Arduino Mega sketch for this module
 * (gist.github.com/taylanpince/d1b1a5b03dd9cb1c58a8); without its long list of gamma, AGC and
 * colour registers, which a black-on-white digit should not need. */
static const uint8_t cam_regs[][2] PROGMEM = {
    {0x3A, 0x04}, /* TSLB */
    {0x12, 0x00}, /* COM7: YUV */
    {0x8C, 0x00}, /* RGB444 off */
    {0x04, 0x00}, /* COM1 */
    {0x40, 0xC0}, /* COM15: output range 00..FF */
    {0x14, 0x6A}, /* COM9: AGC ceiling */
    {0x4F, 0x80}, {0x50, 0x80}, {0x51, 0x00}, {0x52, 0x22}, {0x53, 0x5E}, {0x54, 0x80}, /* matrix */
    {0x3D, 0x40}, /* COM13: UV saturation */
    {0x15, 0x02}, /* COM10: VSYNC negative */
    {0x0C, 0x04}, /* COM3: scaling */
    {0x3E, 0x1A}, /* COM14: PCLK / 4, manual scaling */
    {0x70, 0x3A}, {0x71, 0x35}, {0x72, 0x22}, {0x73, 0xF2}, {0xA2, 0x01}, /* scaling: / 4 */
    {0x17, 0x16}, {0x18, 0x04}, {0x32, 0xA4}, /* HSTART, HSTOP, HREF */
    {0x19, 0x02}, {0x1A, 0x7A}, {0x03, 0x0A}, /* VSTART, VSTOP, VREF */
};

static uint8_t cam_init(void)
{
    if (cam_read(0x0A) != 0x76) return 0; /* PID of the OV7670 */
    cam_write(0x12, 0x80);                /* COM7: reset */
    delay(200);
    uint8_t ok = 1;
    for (uint8_t i = 0; i < sizeof cam_regs / sizeof cam_regs[0]; i++)
        ok &= cam_write(pgm_read_byte(&cam_regs[i][0]), pgm_read_byte(&cam_regs[i][1]));
    return ok;
}

/* ---- the FIFO ---- */

/* Waits until VSYNC has the level; 0 after 300 ms. */
static uint8_t wait_vsync(uint8_t high)
{
    uint32_t t0 = millis();
    while (!!(PIND & _BV(VSYNC_BIT)) != high)
        if (millis() - t0 > 300) return 0;
    return 1;
}

/* Lets the camera write one whole frame into the FIFO (VSYNC falls at each frame's start). */
static uint8_t capture(void)
{
    if (!wait_vsync(1) || !wait_vsync(0)) return 0;
    PORTB &= ~_BV(WRST_BIT); /* write pointer to 0 */
    delayMicroseconds(1);
    PORTB |= _BV(WRST_BIT);
    PORTD |= _BV(WEN_BIT);
    uint8_t ok = wait_vsync(1) && wait_vsync(0);
    PORTD &= ~_BV(WEN_BIT);
    return ok;
}

/* Read pointer to 0: RRST low over one RCK pulse. */
static void fifo_rewind(void)
{
    PORTB &= ~_BV(RRST_BIT);
    PORTB |= _BV(RCK_BIT);
    PORTB |= _BV(RRST_BIT);
    PORTB &= ~_BV(RCK_BIT);
}

/* The next byte: valid after RCK's rising edge (the nops: the AVR's input synchroniser) */
static inline __attribute__((always_inline)) uint8_t fifo_byte(void)
{
    PORTB |= _BV(RCK_BIT);
    __asm__ __volatile__("nop\n\tnop\n\t");
    uint8_t b = (PINC & 0x0F) | (PIND & 0xF0);
    PORTB &= ~_BV(RCK_BIT);
    return b;
}

static void fifo_skip(uint16_t pairs)
{
    while (pairs--) {
        fifo_byte();
        fifo_byte();
    }
}

static uint8_t ybuf[DIGIT_ROI];

/* One camera row (the FIFO at its start): the Y values of the region's part into ybuf. */
static void read_row(void)
{
    fifo_skip(ROI_X0);
    for (uint8_t x = 0; x < DIGIT_ROI; x++) {
        uint8_t b0 = fifo_byte(), b1 = fifo_byte();
        ybuf[x] = digit_info.ypos ? b1 : b0;
    }
    fifo_skip(FRAME_W - ROI_X0 - DIGIT_ROI);
}

/* ---- the digit ---- */

static uint8_t preview, view;

static void print_row(const uint8_t *v, uint8_t n)
{
    static const char shades[] PROGMEM = " .:-=+*#%@";
    for (uint8_t i = 0; i < n; i++) Serial.write(pgm_read_byte(&shades[v[i] * 10 / 256]));
    Serial.println();
}

static void preview_row(const uint8_t *ink, int r)
{
    (void)r;
    print_row(ink, 28);
}

/* A coarse view of the region (4x4 camera pixels per character), between the frame's paper
 * (blank) and ink (@) levels. */
static void show_region(void)
{
    uint16_t acc[DIGIT_ROI / 4];
    uint8_t line[DIGIT_ROI / 4];
    memset(acc, 0, sizeof acc);
    fifo_rewind();
    fifo_skip((uint16_t)ROI_Y0 * FRAME_W);
    for (uint8_t r = 0; r < DIGIT_ROI; r++) {
        read_row();
        for (uint8_t x = 0; x < DIGIT_ROI; x++) acc[x / 4] += ybuf[x];
        if (r % 4 == 3) {
            int range = digit_info.paper > digit_info.ink ? digit_info.paper - digit_info.ink : 1;
            for (uint8_t i = 0; i < DIGIT_ROI / 4; i++) {
                int d = digit_info.paper - acc[i] / 16;
                line[i] = d <= 0 ? 0 : d >= range ? 255 : (uint8_t)(d * 255L / range);
                acc[i] = 0;
            }
            print_row(line, DIGIT_ROI / 4);
        }
    }
}

static int free_ram(void)
{
    extern char __heap_start, *__brkval;
    char top;
    return &top - (__brkval ? __brkval : &__heap_start);
}

void setup(void)
{
    Serial.begin(115200);
    DDRB |= _BV(RRST_BIT) | _BV(RCK_BIT) | _BV(WRST_BIT);
    PORTB |= _BV(RRST_BIT) | _BV(WRST_BIT);
    DDRD |= _BV(WEN_BIT);
    Serial.print(F("uno_camera: fixfold MNIST CNN, network hash 0x"));
    Serial.print(NET_HASH, HEX);
    Serial.print(F(", "));
    Serial.print(free_ram());
    Serial.println(F(" bytes of RAM free"));
    while (!cam_init()) {
        Serial.println(F("no OV7670 on SIOC/SIOD (A5/A4): check the wiring and the pull-ups"));
        delay(2000);
    }
    Serial.println(F("camera ready; p: the network's input, v: the camera's view"));
}

void loop(void)
{
    static int16_t out[NET_OUTPUTS];
    while (Serial.available()) {
        char c = Serial.read();
        if (c == 'p') preview = !preview;
        if (c == 'v') view = 1;
    }
    uint32_t t0 = millis();
    if (!capture()) {
        Serial.println(F("no VSYNC from the camera: check its wiring"));
        delay(1000);
        return;
    }

    /* pass 1: levels, on every second pixel of every second row */
    digit_levels_begin();
    fifo_rewind();
    fifo_skip((uint16_t)ROI_Y0 * FRAME_W);
    for (uint8_t r = 0; r < DIGIT_ROI; r += 2) {
        fifo_skip(ROI_X0);
        for (uint8_t x = 0; x < DIGIT_ROI; x += 2) {
            uint8_t b0 = fifo_byte();
            digit_levels_pair(b0, fifo_byte());
            fifo_skip(1);
        }
        fifo_skip(FRAME_W - ROI_X0 - DIGIT_ROI + FRAME_W);
    }
    int st = digit_levels_end();

    if (view) {
        view = 0;
        show_region();
    }

    /* pass 2: moments */
    if (st == DIGIT_OK) {
        digit_moments_begin();
        fifo_rewind();
        fifo_skip((uint16_t)ROI_Y0 * FRAME_W);
        for (uint8_t r = 0; r < DIGIT_ROI; r++) {
            read_row();
            digit_moments_row(ybuf, r);
        }
        st = digit_moments_end();
    }
    if (st != DIGIT_OK) {
        Serial.println(st == DIGIT_FLAT ? F("-  (empty page: no contrast)") : F("-  (no digit)"));
        return;
    }

    /* pass 3: the network */
    digit_preview = preview ? preview_row : 0;
    digit_feed_begin(out);
    fifo_rewind();
    fifo_skip((uint16_t)ROI_Y0 * FRAME_W);
    for (uint8_t r = 0; r < DIGIT_ROI; r++) {
        read_row();
        digit_feed_row(ybuf, r);
    }
    digit_feed_end();

    uint8_t best = (uint8_t)net_argmax(out), second = best ? 0 : 1;
    for (uint8_t i = 0; i < NET_OUTPUTS; i++)
        if (i != best && out[i] > out[second]) second = i;
    Serial.print(best);
    Serial.print(out[best] - out[second] < MIN_MARGIN ? F("? ") : F("  "));
    Serial.print(F("(score "));
    Serial.print(out[best] / (float)(1 << NET_FRAC), 1);
    Serial.print(F(", then "));
    Serial.print(second);
    Serial.print(F(": "));
    Serial.print(out[second] / (float)(1 << NET_FRAC), 1);
    Serial.print(F("; paper "));
    Serial.print(digit_info.paper);
    Serial.print(F(", ink "));
    Serial.print(digit_info.ink);
    Serial.print(F(", "));
    Serial.print(millis() - t0);
    Serial.println(F(" ms)"));
}
