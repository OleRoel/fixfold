/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception */
/*
 * sim.c - runs an AVR firmware (check_avr.c) in libsimavr: its UART0 output goes to stdout.
 *
 *   sim FIRMWARE.elf MCU MAX-CYCLES
 *
 * The firmware writes its result into GPIOR0 (0: all vectors bit-exact) and then sleeps with
 * interrupts off, which ends the simulation. Exit status: that result; 3 if the firmware crashed
 * or ran past MAX-CYCLES, 2 for a firmware that cannot be loaded. (simavr's own UART echo and
 * console register printed nothing in simavr 1.6, hence this program.)
 */
#include <stdio.h>
#include <stdlib.h>

#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>

#define GPIOR0_ADDR 0x3e /* data address of GPIOR0 on the ATmega328P and ATmega2560 */

static void uart_out(struct avr_irq_t *irq, uint32_t value, void *param)
{
    (void)irq;
    (void)param;
    putchar((int)value);
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: sim FIRMWARE.elf MCU MAX-CYCLES\n");
        return 2;
    }
    elf_firmware_t fw = {0};
    if (elf_read_firmware(argv[1], &fw)) {
        fprintf(stderr, "%s: cannot read the firmware\n", argv[1]);
        return 2;
    }
    fw.frequency = 16000000;
    avr_t *avr = avr_make_mcu_by_name(argv[2]);
    if (!avr) {
        fprintf(stderr, "%s: unknown MCU\n", argv[2]);
        return 2;
    }
    avr_init(avr);
    avr->log = LOG_ERROR;
    avr_load_firmware(avr, &fw);

    uint32_t flags = 0;
    avr_ioctl(avr, AVR_IOCTL_UART_GET_FLAGS('0'), &flags);
    flags &= ~AVR_UART_FLAG_STDIO;
    avr_ioctl(avr, AVR_IOCTL_UART_SET_FLAGS('0'), &flags);
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_OUTPUT), uart_out, NULL);

    const avr_cycle_count_t limit = strtoull(argv[3], NULL, 10);
    int state;
    do state = avr_run(avr);
    while (state != cpu_Done && state != cpu_Crashed && avr->cycle < limit);
    fflush(stdout);
    if (state != cpu_Done) {
        fprintf(stderr, "%s: %s after %llu cycles\n", argv[1], state == cpu_Crashed ? "crashed" : "did not finish",
                (unsigned long long)avr->cycle);
        return 3;
    }
    return avr->data[GPIOR0_ADDR];
}
