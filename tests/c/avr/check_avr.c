/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * check_avr.c - the generated C network (fixfold c, Gen.C) on an AVR at 16 MHz against a golden
 * file, as tests/c/check.c does on a PC.
 *
 * Built with avr-gcc -std=gnu11 with one generated net.c / net.h and golden_avr.h (golden2c.awk:
 * the golden vectors as arrays in flash). Runs every vector, compares the hash, every output and
 * the argmax, and measures the cycles of net_forward with Timer1. Prints one line on UART0
 * (115200 baud, so it also runs on a board, e.g. an Arduino Mega) and writes the result into
 * GPIOR0 (0: everything matches) for tests/c/avr/sim.c. A streamed network (fixfold c --stream:
 * net.h defines NET_ROWS) gets each vector row by row from flash, without the whole input in RAM;
 * net_row must report the end exactly at the last row. Also measures the stack: the free RAM is
 * filled with a pattern at the start, and the lowest address the stack overwrote is reported.
 */
#include <avr/interrupt.h>
#include <avr/io.h>
#include <avr/sleep.h>
#include <stdio.h>

#include "net.h"
#include "golden_avr.h"

static int put(char c, FILE *f)
{
    (void)f;
    while (!(UCSR0A & (1 << UDRE0))) {}
    UDR0 = (uint8_t)c;
    return 0;
}
static FILE uart = FDEV_SETUP_STREAM(put, NULL, _FDEV_SETUP_WRITE);

/* Timer1 without prescaler, overflows counted: a 32-bit cycle count */
static volatile uint16_t overflows;
ISR(TIMER1_OVF_vect) { overflows++; }

static uint32_t cycles(void)
{
    const uint8_t sreg = SREG;
    cli();
    uint16_t t = TCNT1, o = overflows;
    if ((TIFR1 & (1 << TOV1)) && t < 0x8000) o++; /* an overflow not yet counted */
    SREG = sreg;
    return ((uint32_t)o << 16) | t;
}

static int16_t y[NET_OUTPUTS];
static int row_errors;

/* stack painting: from the end of the static data (no heap is used) to just below the stack */
extern uint8_t __heap_start;
#define PAINT 0xAA

static void paint_stack(void)
{
    for (uint8_t *p = &__heap_start; p < (uint8_t *)SP - 32; p++) *p = PAINT;
}

static unsigned stack_used(void)
{
    const uint8_t *p = &__heap_start;
    while (p <= (const uint8_t *)RAMEND && *p == PAINT) p++;
    return (unsigned)(RAMEND - (uint16_t)p + 1);
}

#ifdef NET_ROWS
/* vector v, in ONNX's order [C][H][W], as rows [C][W] */
static void forward(int v)
{
    static net_value row[NET_CHANNELS * NET_COLS];
    for (int r = 0; r < NET_ROWS; r++) {
        for (int c = 0; c < NET_CHANNELS; c++)
            for (int i = 0; i < NET_COLS; i++) row[c * NET_COLS + i] = golden_in[v][(c * NET_ROWS + r) * NET_COLS + i];
        if (net_row(row, y) != (r == NET_ROWS - 1)) row_errors++;
    }
}
#else
static net_value x[NET_INPUTS];

static void forward(int v)
{
    for (int i = 0; i < NET_INPUTS; i++) x[i] = golden_in[v][i];
    net_forward(x, y);
}
#endif

int main(void)
{
    paint_stack();
    UBRR0 = 16; /* 115200 baud at 16 MHz with U2X0 */
    UCSR0A = 1 << U2X0;
    UCSR0B = 1 << TXEN0;
    stdout = &uart;
    TCCR1A = 0;
    TCCR1B = 1 << CS10;
    TIMSK1 = 1 << TOIE1;
    sei();

    int exact = 0, argmax_ok = 0, first_bad = 0;
    uint32_t most = 0;
    for (int v = 0; v < GOLDEN_N; v++) {
        const uint32_t t0 = cycles();
        forward(v); /* (copying the inputs from flash is part of the count) */
        const uint32_t t = cycles() - t0;
        if (t > most) most = t;
        int ok = 1;
        for (int o = 0; o < NET_OUTPUTS; o++) ok &= y[o] == golden_out[v][o];
        const int am_ok = net_argmax(y) == golden_argmax[v];
        exact += ok;
        argmax_ok += am_ok;
        if (!(ok && am_ok) && !first_bad) first_bad = v + 1;
    }
    const int hash_ok = GOLDEN_HASH == NET_HASH;
    printf("hash %s, %d/%d bit-exact, argmax %d/%d, %lu cycles per vector (%lu us at 16 MHz)", hash_ok ? "ok" : "MISMATCH",
           exact, GOLDEN_N, argmax_ok, GOLDEN_N, (unsigned long)most, (unsigned long)(most / 16));
    if (first_bad) printf(" (first difference: vector %d)", first_bad);
    if (row_errors) printf(", net_row reported the end %d times at the wrong row", row_errors);
    printf(", stack %u B\n", stack_used());

    GPIOR0 = !(hash_ok && exact == GOLDEN_N && argmax_ok == GOLDEN_N && !row_errors);
    for (volatile uint16_t i = 0; i < 4000; i++) {} /* the last characters leave the UART */
    cli();
    sleep_mode(); /* with interrupts off: the end of the simulation */
    for (;;) {}
}
