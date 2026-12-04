/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * sim_camera.c - examples/uno_camera on an ATmega328P in libsimavr, with a simulated OV7670 +
 * AL422B FIFO module wired as in the sketch's README:
 *
 *   sim_camera FIRMWARE.elf FRAME.bin RESULTS MAX-CYCLES
 *
 * FRAME.bin: the frame the camera sees (160x120 YUV 4:2:2, 38400 bytes). The firmware's UART
 * output goes to stdout; once it says "camera ready", the simulation sends 'p' and 'v' (the
 * network's input and the camera's view), and it ends after RESULTS result lines.
 *
 * The camera, as the sketch's sources describe the module:
 *   - SCCB slave 0x42/0x43 on PC4 (SIOD) and PC5 (SIOC), open drain (a line is low while the
 *     firmware sets its DDR bit or the camera pulls it), PID 0x76 in register 0x0A;
 *   - VSYNC on PD2: a frame every 533,333 cycles (30 frames a second at 16 MHz), low for the
 *     first 10,000 (negative, COM10 = 0x02); the active part of a frame follows;
 *   - the FIFO stores a frame when write enable (WR, PD3) is high during the whole active part
 *     and WRST (PB2) was pulsed since the last frame started; WR high without that pulse is an
 *     error (the FIFO would write past the frame);
 *   - read side: an RCK (PB1) rising edge with RRST (PB0) low sets the read address to 0, without
 *     a byte; every other rising edge puts the next byte on D0-D3 = PC0-PC3, D4-D7 = PD4-PD7.
 *
 * At the end: the register writes, FIFO errors, and the RAM the firmware never touched (filled
 * with a pattern before the start). Exit status 0 if RESULTS lines came and nothing went wrong.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <simavr/avr_ioport.h>
#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>

#define FRAME_BYTES (160 * 120 * 2)
#define PERIOD 533333
#define SYNC 10000
#define RAM_START 0x100
#define RAM_END 0x8ff
#define PATTERN 0xa5

static avr_t *avr;
static uint8_t frame[FRAME_BYTES], fifo[FRAME_BYTES];
static int errors, results, want, ready;
static char line[256];
static size_t len;

/* ---- UART ---- */

static void uart_out(struct avr_irq_t *irq, uint32_t value, void *param)
{
    (void)irq;
    (void)param;
    putchar((int)value);
    if (value != '\n') {
        if (len < sizeof line - 1) line[len++] = (char)value;
        return;
    }
    line[len] = 0;
    len = 0;
    if (strstr(line, "camera ready")) {
        ready = 1;
        avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_INPUT), 'p');
        avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_INPUT), 'v');
    } else if (ready && (!strncmp(line, "-  (", 4) ||
                         (line[0] >= '0' && line[0] <= '9' && line[1] != 0 && strchr("? ", line[1]))))
        results++;
}

/* ---- SCCB ---- */

static uint8_t regs[256], ddr_c, slave_low, scl = 1, sda = 1;
static int phase, bits, mode, nwrites; /* phase: 0 idle, 1 address, 2 register, 3 value, 4 read */
static uint8_t byte, reg, acking, reading_pid;

static void set_sda_pin(void)
{
    avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('C'), 4), !slave_low);
}

static void got_byte(void)
{
    acking = 1;
    if (phase == 1) {
        if ((byte & 0xfe) != 0x42) { acking = 0; phase = 0; return; }
        phase = byte & 1 ? 4 : 2;
    } else if (phase == 2) {
        reg = byte;
        phase = 3;
    } else if (phase == 3) {
        regs[reg] = byte;
        nwrites++;
        if (reg == 0x12 && byte & 0x80) { /* COM7 reset */
            memset(regs, 0, sizeof regs);
            regs[0x0a] = 0x76;
            regs[0x0b] = 0x73;
        }
        reg++;
    }
}

static void sccb(struct avr_irq_t *irq, uint32_t value, void *param)
{
    (void)irq;
    (void)param;
    ddr_c = (uint8_t)value;
    uint8_t nscl = !(ddr_c & 0x20), nsda = !(ddr_c & 0x10) && !slave_low;
    if (scl && nscl && sda != nsda) { /* SDA changes while SCL is high: start or stop */
        phase = nsda ? 0 : 1;
        bits = 0;
        byte = 0;
        mode = 0;
    } else if (!scl && nscl) { /* rising: a bit */
        if (mode == 0 && bits < 8) {
            byte = (uint8_t)(byte << 1 | nsda);
            if (++bits == 8) mode = 1; /* ack next */
        } else if (mode == 3) {        /* the master's ack or nack after a read byte */
            mode = nsda ? 0 : 2;
            if (mode == 2) { bits = 0; byte = regs[reg++]; }
        }
    } else if (scl && !nscl) { /* falling */
        if (mode == 1 && bits == 8) {
            got_byte();
            slave_low = acking;
            bits = 9;
        } else if (mode == 1 && bits == 9) {
            slave_low = 0;
            bits = 0;
            byte = 0;
            if (phase == 4 && acking) { /* reading: the register's bits follow */
                mode = 2;
                byte = regs[reg];
                if (reg == 0x0a) reading_pid = 1;
                reg++;
            } else
                mode = 0;
        }
        if (mode == 2) { /* sending: the next bit, then free the line for the master's ack */
            if (bits < 8) {
                slave_low = !(byte & (0x80 >> bits));
                bits++;
            } else {
                slave_low = 0;
                mode = 3;
            }
        }
    }
    nsda = !(ddr_c & 0x10) && !slave_low;
    scl = nscl;
    sda = nsda;
    set_sda_pin();
}

/* ---- VSYNC and the FIFO ---- */

static uint8_t wen, wrst_seen, capturing, rrst = 1, have_frame;
static uint32_t rptr;
static int frames_stored;

static avr_cycle_count_t vsync(struct avr_t *a, avr_cycle_count_t when, void *param)
{
    (void)a;
    int falling = param != NULL;
    avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('D'), 2), !falling);
    if (falling) { /* a frame starts: the last one is complete */
        if (capturing && wen) {
            memcpy(fifo, frame, sizeof fifo);
            have_frame = 1;
            frames_stored++;
        }
        capturing = 0;
        wrst_seen = 0;
        avr_cycle_timer_register(avr, SYNC, vsync, NULL);
    } else { /* the active part starts */
        if (wen && !wrst_seen) {
            fprintf(stderr, "sim_camera: write enable without WRST at cycle %llu\n", (unsigned long long)when);
            errors++;
        }
        capturing = wen && wrst_seen;
        avr_cycle_timer_register(avr, PERIOD - SYNC, vsync, (void *)1);
    }
    return 0;
}

static void put_byte(uint8_t b)
{
    for (int i = 0; i < 4; i++) {
        avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('C'), i), (b >> i) & 1);
        avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('D'), 4 + i), (b >> (4 + i)) & 1);
    }
}

static void pin_b(struct avr_irq_t *irq, uint32_t value, void *param)
{
    (void)irq;
    int bit = (int)(intptr_t)param;
    if (bit == 0) rrst = (uint8_t)value;
    if (bit == 2 && value) wrst_seen = 1;
    if (bit == 1 && value) { /* RCK rising */
        if (!rrst) { rptr = 0; return; }
        if (!have_frame || rptr >= FRAME_BYTES) {
            if (errors++ < 3) fprintf(stderr, "sim_camera: read %s at byte %lu\n",
                                      have_frame ? "past the frame" : "before a frame was stored", (unsigned long)rptr);
            put_byte(0xff);
            rptr++;
            return;
        }
        put_byte(fifo[rptr++]);
    }
}

static void pin_wen(struct avr_irq_t *irq, uint32_t value, void *param)
{
    (void)irq;
    (void)param;
    wen = (uint8_t)value;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr, "usage: sim_camera FIRMWARE.elf FRAME.bin RESULTS MAX-CYCLES\n");
        return 2;
    }
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(frame, 1, sizeof frame, f) != sizeof frame) {
        fprintf(stderr, "%s: cannot read %d bytes\n", argv[2], FRAME_BYTES);
        return 2;
    }
    fclose(f);
    want = atoi(argv[3]);
    elf_firmware_t fw = {0};
    if (elf_read_firmware(argv[1], &fw)) {
        fprintf(stderr, "%s: cannot read the firmware\n", argv[1]);
        return 2;
    }
    fw.frequency = 16000000;
    avr = avr_make_mcu_by_name("atmega328p");
    avr_init(avr);
    avr->log = LOG_ERROR;
    avr_load_firmware(avr, &fw);
    memset(avr->data + RAM_START, PATTERN, RAM_END - RAM_START + 1);

    uint32_t flags = 0;
    avr_ioctl(avr, AVR_IOCTL_UART_GET_FLAGS('0'), &flags);
    flags &= ~AVR_UART_FLAG_STDIO;
    avr_ioctl(avr, AVR_IOCTL_UART_SET_FLAGS('0'), &flags);
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_OUTPUT), uart_out, NULL);

    regs[0x0a] = 0x76;
    regs[0x0b] = 0x73;
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('C'), IOPORT_IRQ_DIRECTION_ALL), sccb, NULL);
    avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('C'), 5), 1);
    set_sda_pin();
    for (int b = 0; b < 3; b++)
        avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('B'), b), pin_b, (void *)(intptr_t)b);
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('D'), 3), pin_wen, NULL);
    avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('D'), 2), 1);
    avr_cycle_timer_register(avr, PERIOD - SYNC, vsync, (void *)1);

    const avr_cycle_count_t limit = strtoull(argv[4], NULL, 10);
    int state;
    do state = avr_run(avr);
    while (state != cpu_Done && state != cpu_Crashed && avr->cycle < limit && results < want);
    fflush(stdout);

    int untouched = 0, run = 0; /* the longest stretch of RAM still holding the pattern */
    for (int a = RAM_START; a <= RAM_END; a++) {
        run = avr->data[a] == PATTERN ? run + 1 : 0;
        if (run > untouched) untouched = run;
    }
    int ok = results >= want && !errors && reading_pid && state != cpu_Crashed;
    fprintf(stderr, "sim_camera: %d result lines after %.1f M cycles, PID read %s, %d register writes "
            "(COM10 0x%02x), %d frames stored, %d FIFO errors, %d bytes of RAM never touched%s\n",
            results, avr->cycle / 1e6, reading_pid ? "yes" : "no", nwrites, regs[0x15], frames_stored,
            errors, untouched, state == cpu_Crashed ? ", CRASHED" : "");
    return !ok;
}
