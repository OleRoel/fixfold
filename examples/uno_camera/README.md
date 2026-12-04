# uno_camera: handwritten digits on an Arduino Uno

An Arduino Uno looks at a digit on paper through an OV7670 camera module with an AL422B FIFO and
classifies it with fixfold's MNIST CNN (`tests/models/mnist_cnn.onnx`) in 8 bits (Q4.4). The
network is generated with `fixfold c --stream`: it takes the image row by row, so it needs about
1 KB of the Uno's 2 KB of RAM, and the 28×28 image never has to be in RAM at all.

**Status:** built for the Uno and tested in simulation (`make uno-camera-test`, below); not yet
run on real hardware. The register values and the FIFO protocol come from an existing sketch for
this module (see Sources), not from a module on my desk.

## Parts

- Arduino Uno (ATmega328P, 5 V, 16 MHz)
- OV7670 camera module with AL422B FIFO, the 22-pin board (3V3, GND, SIOC, SIOD, VSYNC, HREF,
  D0–D7, RST, PWDN, STR, RCK, WR, OE, WRST, RRST)
- 4 voltage dividers for the signals from the Uno to the camera, e.g. 2.2 kΩ in series and 3.3 kΩ
  to GND each (5 V → 3 V), or a 4-channel level shifter
- If the module has no pull-ups on SIOC/SIOD: 2 × 4.7 kΩ from them to 3.3 V

## Wiring

| Camera | Uno | |
|---|---|---|
| 3V3 | 3.3V | |
| GND | GND | |
| SIOC | A5 | SCCB clock; open drain, the pull-up sets the level |
| SIOD | A4 | SCCB data; open drain |
| VSYNC | D2 | |
| D0, D1, D2, D3 | A0, A1, A2, A3 | |
| D4, D5, D6, D7 | D4, D5, D6, D7 | |
| WR | D3 | through a divider; write enable (high: the FIFO stores pixels while HREF is high) |
| RRST | D8 | through a divider |
| RCK | D9 | through a divider; read clock |
| WRST | D10 | through a divider; only on modules that have it as a pin (on others VSYNC resets the write address itself) |
| OE | GND | outputs always on |
| PWDN | GND | |
| RST | 3.3V | |
| HREF, STR | not connected | |

The labels differ between boards (WR is also WEN or WE, RCK also RCLK). Check the labels printed on yours.

The module runs at 3.3 V. The Uno's outputs are 5 V, hence the dividers on WR, RRST, RCK and
WRST. The sketch never drives SIOC and SIOD high: it only pulls them low or lets go of them, so
they stay at the pull-ups' 3.3 V. In the other direction, the camera's 3.3 V reads as high on the
Uno, whose threshold at 5 V is 3.0 V. That works, with little margin. A 3.3 V Arduino (Pro Mini,
8 MHz) avoids both issues but runs the network at half the speed.

## Building

```sh
make uno-camera   # writes net.c, net.h, fixfold_ops.h of the network into this folder
```

Without the Makefile: `fixfold c tests/models/mnist_cnn.onnx --bits 8 --frac 4 --stream --out
examples/uno_camera`. Then open `uno_camera.ino` in the Arduino IDE, choose *Arduino Uno*, and
upload. On AVR, `net.c` raises its own optimisation to `-O3`; without that, under the IDE's `-Os`,
the network would take almost 4 times as long.

## Using it

Open the serial monitor at 115200 baud. The sketch prints the free RAM and checks the camera
(product ID 0x76), then classifies one frame after another:

```
7  (score 12.8, then 1: 3.2; paper 196, ink 44, 582 ms)
```

- The first field is the digit. A `?` after it means unsure: it led the second best by less than
  2.5. `-` means no digit was found (an empty page, or no ink).
- `paper` and `ink` are the grey levels found in the frame.
- The time is the whole cycle: waiting for a frame, three reads of it, and the network. The
  network takes about 0.37 s of it.

Send `v` for a coarse picture of the region the digit must be in. It is the middle 96×96 pixels
of the 160×120 frame, printed as 24×24 characters, `@` for dark. Use it to aim the camera. Send
`p` to toggle the network's 28×28 input, printed before each result.

Tips:
- Write with a thick dark pen on white paper.
- The digit's longer side should fill about half to two thirds of the region.
- Keep the light even: the sketch takes the median grey as paper, and dark corners count as ink.

## How it works

The frame (QQVGA, 160×120, YUV 4:2:2) goes into the FIFO and is read three times (`digit.h`):

1. **Levels.** Uses a sample of the region (every second pixel of every second row).
   - The paper's grey is the median, the ink's is the darkest 1 %.
   - It also finds which byte of each pair is Y (luminance): the colour bytes stay near 128 on
     grey paper.
2. **Moments.** The ink is the paper's grey minus the pixel's, stretched to 0…255; values below
   64 count as paper. From it come the centre of mass and the bounding box.
3. **Network input.** Prepared as MNIST's digits are:
   - the bounding box's longer side is scaled to 20 pixels, by area averaging;
   - the centre of mass goes to the middle of the 28×28 image;
   - each finished row goes to `net_row`, as MNIST's `x = v / 252.45 + 0.01` in Q4.4.

This is the same preparation as SiliconBrain's camera on the FPGA, without its flat-field
correction. It uses only integer arithmetic, so `digit.c` computes the same on a PC as on the
Uno, which the test relies on.

Memory (Uno build, with the Arduino core):
- flash: 21.1 KB of 32 KB;
- static RAM: 1,402 of 2,048 bytes. The network takes about 850 of them, `digit.c` about 260, and the
  serial port's buffers most of the rest;
- in the simulation, about 380 bytes of RAM were never touched, stack included.

## Tests

`make uno-camera-test` (podman):

- **`digit.c` and the network on the PC.**
  - The 18 MNIST images of the golden file are drawn onto synthetic camera frames: enlarged 2 or
    3 times, shifted, on paper that darkens towards the corners, with noise, alternately as YUYV
    and UYVY.
  - In every frame the Y byte is found, and the digit is the same as the network gives for the
    original image.
  - The 28×28 input differs from the original by 8 of 255 on average. That is less than the
    original moved by one pixel (16.5).
  - An empty page and a speck of dirt are rejected.
- **The sketch on a simulated Uno.**
  - It is built as the Arduino IDE builds it: Debian's `arduino-core-avr` 1.8.7 and the IDE's
    flags (`-Os -flto`).
  - It runs in simavr with a simulated camera: SCCB, VSYNC and the FIFO, as described under
    Sources.
  - For two frames, the preview and the result line equal the PC's. A sketch that took the wrong
    byte of a pixel pair fails this test.

Not covered: the real module's timing and image quality.

## When it does not work

- **`no OV7670 on SIOC/SIOD`**: check SIOC and SIOD, the pull-ups, and 3.3 V and GND.
- **`no VSYNC from the camera`**: check VSYNC. If the sensor's clock does not run, there is no
  VSYNC either; the module has its own oscillator.
- **The `v` picture is garbled or shifted**: try another value of register 0xA2 (pixel delay,
  0x01 here) or of HSTART/HSTOP (0x17/0x18). If whole bytes are mixed up, add a `nop` in
  `fifo_byte`.
- **The image is too dark, too light or noisy**: the sketch writes only the registers it needs.
  The sketch under Sources also writes a long list of gamma, exposure and colour settings, which
  can be added to `cam_regs`.
- **Wrong digits although the `p` preview looks right**: the CNN was trained on MNIST scans, not
  camera images. SiliconBrain's network got better after training on camera images.

## Sources

- The register values (QQVGA, YUV, VSYNC negative), the capture and the read sequence: the
  Arduino Mega sketch for this module at
  [gist.github.com/taylanpince/d1b1a5b03dd9cb1c58a8](https://gist.github.com/taylanpince/d1b1a5b03dd9cb1c58a8).
  It writes the write reset and write enable on VSYNC's falling edge and reads a byte after
  RCK's rising edge.
- On the module's NAND gate of HREF and write enable, and VSYNC driving WRST on V2 boards:
  [Beyond Logic, *OV7670 Camera Module with AL422 FIFO Theory of Operation*](https://wiki.beyondlogic.org/index.php/OV7670_Camera_Module_with_AL422_FIFO_Theory_of_Operation),
  as quoted in search results (the page itself did not load).
