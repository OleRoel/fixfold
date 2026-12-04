# pi_webcam: handwritten digits through a USB webcam

A Raspberry Pi, or any Linux PC, reads a digit on paper through a USB webcam and classifies it
with fixfold's MNIST CNN in 8 bits (Q4.4). It uses the same code as
[`examples/uno_camera`](../uno_camera) on an Arduino Uno:
- the same image preparation (`digit.c`);
- the same generated network (`fixfold c --stream`), so the integers are the same.

On the Uno a digit takes 0.6 s. Here the camera's frame rate sets the pace.

**Status:** tested on synthetic webcam frames, on x86 and on aarch64 (QEMU, Debian bookworm), but
not yet with a real webcam.

## Building

On the PC with fixfold:

```sh
make pi-webcam
```

This writes:
- `build/pi_webcam/pi_webcam`, for this PC;
- `build/pi_webcam/pi_webcam-aarch64`, a static binary for a 64-bit Raspberry Pi OS: copy it
  over, it needs nothing installed. Only built if a cross compiler is set (`CROSS_CC`).
- `build/pi_webcam/src`, all sources including the generated network. To build on the Pi
  instead, copy that folder and run:

```sh
cc -O2 -o pi_webcam *.c
```

## Using it

```sh
./pi_webcam            # /dev/video0 at 640x480; Ctrl-C ends
./pi_webcam -p         # with the network's 28x28 input for each result
```

It prints a line whenever the result changes:

```
0  (score 18.5, then 6: 9.3; paper 196, ink 44; 299 us)
```

- The first field is the digit. A `?` after it means unsure: it led the second best by less than
  2.5. `-` means no digit was found (an empty page, or no ink).
- `paper` and `ink` are the grey levels found in the frame.
- The time is the computing time per frame: the image preparation and the network.

The digit has to be in the middle square of the frame (480×480 of 640×480, smaller with `-z`).
**Only paper (or a white screen) and the digit may be in it.** A dark room, a hand or the edge of
the sheet in the region spoils the paper and ink levels, and the answers no longer depend on the
digit. The digit should fill about half to two thirds of the height. Write with a thick dark pen
on white paper, in even light.

Options:
- `-d DEVICE`: another camera.
- `-s WxH`: another frame size (the camera may choose a nearby one).
- `-z F`: zoom. The region becomes the middle F×96 camera pixels (`-z 2`: 192×192, `-z 1`:
  96×96). The default is the largest square that fits.
- `-a`: a line for every frame.
- `-w FILE`: writes one frame (raw YUYV) and exits. `-r FILE` classifies it again, e.g. on
  another machine or after a change to `digit.c`.

## Test bench: digits on a phone

`phone_bench.py` (Python's standard library only) shows MNIST digits on a phone held or propped
in front of the webcam, like SiliconBrain's iPad bench:

```sh
python3 examples/pi_webcam/phone_bench.py                       # the 18 digits of the golden file
python3 examples/pi_webcam/phone_bench.py --mnist mnist_test.csv --n 100 --camera /dev/video0
```

- **On the phone:** open `http://<this machine>:8765/` (the port must be open in the firewall).
  The bench prints the address as a QR code at the start, and `/view` shows it too.
  - The page starts with an alignment square. Use the buttons to set its size and position;
    they are stored in the phone's browser. "done" hides the buttons, a tap in the top left
    corner brings them back.
  - "next" shows the next digit, black on white, shifted and scaled at random as on
    SiliconBrain's bench (`--plain`: neither).
- **With `--camera`:** the bench also runs `pi_webcam`. `http://localhost:8765/view` shows the
  camera's region (what the network looks at) and the last result: aim the camera so that the
  phone's square fills the region. "start run" then measures every digit:
  1. it shows the digit and waits until the phone reports it on screen;
  2. it waits 0.5 s for the camera's delay;
  3. it takes 5 results of `pi_webcam`.

  It writes `build/pi_webcam/bench.csv` and a summary (right by majority, per frame, unsure, no
  digit, by scale). "stop" ends a run early.
- **`--zoom 2`:** a phone fills the 192×192 region from about 20 cm, where a fixed-focus webcam
  is still sharp. Without zoom it would have to be about 10 cm from the camera. `/view` warns in
  red while the region's edge is not white.
- **Hold the phone steady:** prop it up instead of holding it.
  - The first run, held in the hand, without zoom, with a phone that dimmed itself: 20/100,
    with answers that hardly depended on the digit.
  - `make pi-webcam-test` reproduces this: with the room in the region the digit is wrong, with
    zoom 2 all are right.
- **Phone settings:** turn off auto-lock and automatic brightness, and set the brightness high.
  Over plain HTTP the browser does not keep the screen on.

## First test runs (2026-12-04)

A laptop's webcam, a phone held in the hand in front of it, 100 random MNIST test digits each
shifted and scaled at random, 5 frames per digit. These are test runs of the bench, not
measurements: the phone was held in the hand and swayed a lot.

| Run | Setup | Right (majority of 5 frames) |
|---|---|---|
| 1 | no zoom (region 480×480); the phone dimmed itself | 20/100 |
| 2 | `--zoom 2` (region 192×192) | 78/100: digits 1–25 7/25, then **71/75** |

- **Run 1:** the room around the phone was in the region. The answers came in long runs,
  independent of the digit shown.
- **Run 2:**
  - It settled after about 25 digits; before that, most frames were "unsure".
  - The 4 later errors were all zeros.
  - The same 100 digits with the same shifts and scales, drawn digitally into the region and run
    through `frame.c` and the network: 100/100. The errors are the camera's.
  - With the previous digit instead of the current one, the answers agree 8 times in 99, so the
    errors are not a delay.

## How it works

`pi_webcam.c` reads the camera with V4L2, in YUYV (YUV 4:2:2), which almost all USB webcams
offer up to 640×480.

`frame.c` averages the frame's middle square down to 96×96 pixels, the region the Uno uses. On
the Uno this square is the middle 96×96 of a 160×120 frame. From there it is the same code as on
the Uno (`digit.c`, see its README):
- levels, ink and threshold;
- the bounding box scaled to 20 pixels, the centre of mass in the middle;
- row by row into the network.

## Tests

`make pi-webcam-test`:

- **`frame.c`, `digit.c` and the network.** The 18 MNIST images of the golden file are drawn
  onto synthetic webcam frames: 640×480 with the digit at three sizes and shifted, and 320×240.
  The paper darkens towards the corners, and there is noise.
  - All 72 frames give the same digit as the network on the original image.
  - Rows with padding (V4L2's `bytesperline`) give the same outputs.
  - An empty page and a speck are rejected.
- **`pi_webcam -r`** on one of these frames gives the same digit.
- **Both again for aarch64** (`CROSS_CC`, static) under QEMU.

The build on the Pi (`cc -O2 -o pi_webcam *.c`) was also checked in a Debian bookworm arm64
container, with Debian's gcc 12.

## When it does not work

- **`Permission denied`**: the user must be in the group `video`.
- **`not a camera with streaming capture`**: on a PC with a built-in camera, `/dev/video0` may
  be another device. Try `-d /dev/video2`, or check `v4l2-ctl --list-devices`.
- **`no YUYV at 640x480`**: `v4l2-ctl --list-formats-ext` lists what the camera has; try
  `-s 320x240`. Cameras that only deliver MJPEG are not supported.
- **Wrong digits**: look at the input with `-p`. If it looks right, it is the network. The CNN
  was trained on MNIST scans, not on camera images.
