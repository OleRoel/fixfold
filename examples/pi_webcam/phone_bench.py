#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
"""phone_bench.py - MNIST digits on a phone held in front of the webcam, for pi_webcam.

The phone opens http://<this machine>:8765/ and shows one digit at a time, black on white, in
a square whose size and position are set once on the phone (alignment mode; stored in the
phone's browser). Without a camera the server only shows the digits (tap "next" on the phone).
With --camera it also runs pi_webcam on the camera; http://<this machine>:8765/view shows the
camera's region (what the network looks at) and the last result, to aim the camera, and
"start run" there or on the phone measures every digit of the list: set it, wait until the
phone shows it, skip the camera's delay, then take FRAMES results of pi_webcam.

    python3 examples/pi_webcam/phone_bench.py [--mnist CSV] [--n N] [--plain]
    python3 examples/pi_webcam/phone_bench.py --camera /dev/video0 [--zoom F] [--results FILE] ...

The region must show nothing but the white screen (or paper) and the digit: a dark room or hand
in it spoils the levels. --zoom 2 makes it 192x192 camera pixels, which a phone fills from about
20 cm; /view warns while the region's edge is not white.

Digits: the MNIST images of the golden file (default build/cnn_golden.txt; the expected digit is
the CNN's on the original image), or of an MNIST CSV (label, 784 pixels per line; --mnist).
Each is shifted and scaled at random as SiliconBrain's iPad bench does (dx, dy in -4..4 network
pixels, scale 0.7..1.3; --plain: neither). Python's standard library only.

API:
    GET  /                          the phone's page;  GET /view   the camera's region
    GET  /api/current?after=N       long poll (10 s): {"id", "mode": "align"|"image", "ink", "dx", "dy", "scale"}
    POST /api/shown {"id": N}       the phone has image N on screen
    POST /api/next                  the next digit of the list (without a run)
    POST /api/align                 back to the alignment pattern
    POST /api/start                 a measuring run (with --camera);  POST /api/stop   ends it
    GET  /api/state                 {"mode", "current", "shown", "run", "last", "camera"}
    GET  /view.png                  the region pi_webcam saw last (with --camera)
    GET  /qr.png                    the phone's address as a QR code (also printed at the start)
"""

import argparse
import csv
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]


# ---- digits ----

def golden_images(path):
    """The MNIST images of a golden file (inputs in 0..1.02) as ink 0..255, with the reference
    model's argmax as the expected digit."""
    frac, out, cur = 8, [], None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "frac":
            frac = int(w[1])
        elif w[0] == "in":
            x = [int(v) / (1 << frac) for v in w[1:]]
            cur = x if all(0 <= v <= 1.03 for v in x) and max(x) > 0.5 else None
        elif w[0] == "out" and cur is not None:
            ink = [max(0, min(255, round((v - 0.01) * 252.45))) for v in cur]
            out.append((ink, int(w[w.index("argmax") + 1])))
            cur = None
    return out


def csv_images(path):
    out = []
    for row in csv.reader(open(path)):
        if row and row[0].isdigit():
            out.append(([int(v) for v in row[1:785]], int(row[0])))
    return out


# ---- PNG (8-bit grey, no libraries) ----

def png_gray(w, h, data):
    raw = b"".join(b"\x00" + data[y * w:(y + 1) * w] for y in range(h))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def edge_check(pgm):
    """The share of the region's edge (6 pixels wide) darker than 3/4 of its bright parts: a
    phone screen or paper that fills the region gives about 0."""
    w, h, px = pgm
    bright = sorted(px)[int(0.9 * len(px))]
    edge = [px[y * w + x] for y in range(h) for x in range(w) if min(x, y, w - 1 - x, h - 1 - y) < 6]
    return sum(v < 0.75 * bright for v in edge) / len(edge)


def read_pgm(path):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    parts = data.split(b"\n", 3)
    if len(parts) < 4 or parts[0] != b"P5":
        return None
    w, h = map(int, parts[1].split())
    return w, h, parts[3][:w * h]


# ---- QR code (byte mode, error correction level L, versions 1-4; after Nayuki's QR library) ----

QR_VERSIONS = {1: (19, 7, []), 2: (34, 10, [6, 18]), 3: (55, 15, [6, 22]), 4: (80, 20, [6, 26])}


def gf_mul(x, y):
    z = 0
    for i in range(7, -1, -1):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z


def rs_ecc(data, degree):
    div = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            div[j] = gf_mul(div[j], root)
            if j + 1 < degree:
                div[j] ^= div[j + 1]
        root = gf_mul(root, 2)
    rem = [0] * degree
    for b in data:
        f = b ^ rem.pop(0)
        rem.append(0)
        for i, c in enumerate(div):
            rem[i] ^= gf_mul(c, f)
    return rem


def qr_format_bits(mask):
    data = 1 << 3 | mask  # level L: 01
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return (data << 10 | rem) ^ 0x5412


def qr_codewords(text):
    raw = text.encode()
    for ver, (ndata, necc, align) in QR_VERSIONS.items():
        if 4 + 8 + 8 * len(raw) <= 8 * ndata:
            break
    else:
        raise ValueError("text too long for a version 4 QR code")
    bits = [0, 1, 0, 0] + [(len(raw) >> i) & 1 for i in range(7, -1, -1)]
    for b in raw:
        bits += [(b >> i) & 1 for i in range(7, -1, -1)]
    bits += [0] * min(4, 8 * ndata - len(bits))
    bits += [0] * (-len(bits) % 8)
    data = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(data) < ndata:
        data.append(pad)
        pad ^= 0xEC ^ 0x11
    return ver, data + rs_ecc(data, necc), align


def qr_matrix(text):
    """The QR code of text as rows of booleans (True: dark), without the quiet zone."""
    ver, words, align = qr_codewords(text)
    n = 17 + 4 * ver
    m = [[False] * n for _ in range(n)]
    fn = [[False] * n for _ in range(n)]

    def put(x, y, dark):
        m[y][x] = dark
        fn[y][x] = True

    for i in range(n):
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for cx, cy in ((3, 3), (n - 4, 3), (3, n - 4)):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                if 0 <= cx + dx < n and 0 <= cy + dy < n:
                    put(cx + dx, cy + dy, max(abs(dx), abs(dy)) not in (2, 4))
    for ax in align:
        for ay in align:
            if (ax, ay) in ((6, 6), (6, align[-1]), (align[-1], 6)):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    put(ax + dx, ay + dy, max(abs(dx), abs(dy)) != 1)

    def format_(mask):
        b = qr_format_bits(mask)
        bit = [(b >> i) & 1 == 1 for i in range(15)]
        for i in range(6):
            put(8, i, bit[i])
        put(8, 7, bit[6])
        put(8, 8, bit[7])
        put(7, 8, bit[8])
        for i in range(9, 15):
            put(14 - i, 8, bit[i])
        for i in range(8):
            put(n - 1 - i, 8, bit[i])
        for i in range(8, 15):
            put(8, n - 15 + i, bit[i])
        put(8, n - 8, True)

    format_(0)
    i, right = 0, n - 1
    while right >= 1:
        if right == 6:
            right = 5
        for vert in range(n):
            for j in range(2):
                x = right - j
                y = n - 1 - vert if ((right + 1) & 2) == 0 else vert
                if not fn[y][x] and i < 8 * len(words):
                    m[y][x] = (words[i >> 3] >> (7 - (i & 7))) & 1 == 1
                    i += 1
        right -= 2

    masks = [lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
             lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
             lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
             lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0]

    def apply(k):
        for y in range(n):
            for x in range(n):
                if not fn[y][x] and masks[k](x, y):
                    m[y][x] = not m[y][x]

    def penalty():
        p = 0
        for grid in (m, [list(c) for c in zip(*m)]):
            for row in grid:
                run = 1
                for a, b in zip(row, row[1:]):
                    run = run + 1 if a == b else 1
                    p += 3 if run == 5 else 1 if run > 5 else 0
        p += 3 * sum(m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1]
                      for y in range(n - 1) for x in range(n - 1))
        dark = sum(map(sum, m))
        return p + 10 * (abs(20 * dark - 10 * n * n) // (n * n))

    best = None
    for k in range(8):
        apply(k)
        format_(k)
        pk = penalty()
        if best is None or pk < best[0]:
            best = (pk, k)
        apply(k)  # undo (XOR)
    apply(best[1])
    format_(best[1])
    return m


def qr_png(text, scale=8, border=4):
    m = qr_matrix(text)
    n = len(m) + 2 * border
    rows = []
    for y in range(n):
        row = bytes(0 if 0 <= y - border < len(m) and 0 <= x - border < len(m) and m[y - border][x - border] else 255
                    for x in range(n) for _ in range(scale))
        rows += [row] * scale
    return png_gray(n * scale, n * scale, b"".join(rows))


def qr_text(text, border=2):
    """For a terminal with a dark background: light modules as blocks, two rows per line."""
    m = qr_matrix(text)
    n = len(m) + 2 * border
    dark = [[0 <= y - border < len(m) and 0 <= x - border < len(m) and m[y - border][x - border]
             for x in range(n)] for y in range(n)] + [[False] * n]
    return "\n".join("".join(" ▄▀█"[(not dark[y][x]) * 2 + (not dark[y + 1][x])] for x in range(n))
                     for y in range(0, n, 2))


def lan_address():
    """This machine's address in the local network (a UDP socket's route; nothing is sent)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
        try:
            sk.connect(("192.0.2.1", 9))
            return sk.getsockname()[0]
        except OSError:
            return "localhost"


# ---- shared state ----

class Bench:
    def __init__(self, images, plan):
        self.images, self.plan = images, plan  # plan: [(index, dx, dy, scale)]
        self.cond = threading.Condition()
        self.id, self.mode, self.item, self.shown = 0, "align", None, -1
        self.next_manual = 0
        self.lines = []          # pi_webcam's lines: (time, text)
        self.camera = None       # the pi_webcam process
        self.view = None         # its region file
        self.run = "idle"        # idle, running N/M, done: ...
        self.running = False
        self.url = ""
        self.stop = False

    def set_item(self, item):
        with self.cond:
            self.id += 1
            self.mode, self.item = "image", item
            self.cond.notify_all()
            return self.id

    def align(self):
        with self.cond:
            self.id += 1
            self.mode, self.item = "align", None
            self.cond.notify_all()
            return self.id

    def current(self):
        d = {"id": self.id, "mode": self.mode}
        if self.item:
            i, dx, dy, sc = self.item
            d.update(ink=self.images[i][0], dx=dx, dy=dy, scale=sc)
        return d


# ---- the run ----

def measure(bench, frames, settle, results_path):
    n_ok = n_frames_ok = n_frames = n_unsure = n_none = n_skip = 0
    rows = []
    by_scale = {}
    bench.stop = False
    for k, item in enumerate(bench.plan):
        if bench.stop:
            bench.run = f"stopped after {k} digits"
            break
        if bench.camera.poll() is not None:
            bench.run = f"stopped: pi_webcam ended (exit {bench.camera.returncode})"
            break
        bench.run = f"running {k + 1}/{len(bench.plan)}"
        i, dx, dy, sc = item
        want = bench.images[i][1]
        id_ = bench.set_item(item)
        with bench.cond:
            if not bench.cond.wait_for(lambda: bench.shown >= id_, timeout=10):
                n_skip += 1
                rows.append([k, i, want, dx, dy, sc, "", "", "not shown"])
                continue
        t0 = time.monotonic() + settle
        with bench.cond:
            ok = bench.cond.wait_for(lambda: sum(t >= t0 for t, _ in bench.lines) >= frames, timeout=settle + 5)
            got = [s for t, s in bench.lines if t >= t0][:frames]
        if not ok:
            n_skip += 1
            rows.append([k, i, want, dx, dy, sc, "", "", "no frames"])
            continue
        res = []
        for s in got:
            if s.startswith("-"):
                res.append("-")
                n_none += 1
            else:
                res.append(s[0] + ("?" if s[1] == "?" else ""))
                n_unsure += s[1] == "?"
        digits = [r[0] for r in res if r != "-"]
        major = Counter(digits).most_common(1)[0][0] if digits else "-"
        hit = major == str(want)
        n_ok += hit
        n_frames += len(res)
        n_frames_ok += sum(r[0] == str(want) for r in res)
        b = f"{int(sc * 10) / 10:.1f}"
        tot = by_scale.setdefault(b, [0, 0])
        tot[0] += hit
        tot[1] += 1
        rows.append([k, i, want, dx, dy, sc, " ".join(res), major, "ok" if hit else "wrong"])
    bench.align()
    done = len(rows) - n_skip
    with open(results_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "image", "expected", "dx", "dy", "scale", "frames", "majority", "result"])
        w.writerows(rows)
    summary = (f"{n_ok}/{done} digits right (majority of {frames} frames), frames {n_frames_ok}/{n_frames}, "
               f"unsure {n_unsure}, no digit {n_none}, skipped {n_skip}; by scale: "
               + ", ".join(f"{b} {v[0]}/{v[1]}" for b, v in sorted(by_scale.items())))
    if not bench.run.startswith("stopped"):
        bench.run = "done: " + summary
    print(f"run: {summary}\nresults: {results_path}", flush=True)


def read_camera(bench):
    for line in bench.camera.stdout:
        with bench.cond:
            bench.lines.append((time.monotonic(), line.rstrip("\n")))
            del bench.lines[:-300]
            bench.cond.notify_all()


# ---- HTTP ----

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>fixfold bench</title>
<style>
html, body { margin: 0; height: 100%; background: #fff; overflow: hidden; touch-action: none;
  -webkit-user-select: none; user-select: none; font: 16px sans-serif; }
canvas { position: fixed; left: 0; top: 0; }
#ctl { position: fixed; left: 8px; bottom: 8px; right: 8px; display: flex; flex-wrap: wrap; gap: 6px; }
#ctl button { font-size: 18px; min-width: 52px; min-height: 44px; }
#info { position: fixed; left: 8px; top: 8px; color: #888; font-size: 13px; }
#corner { position: fixed; left: 0; top: 0; width: 60px; height: 60px; }
</style></head><body>
<canvas id="c"></canvas><div id="info"></div><div id="corner"></div>
<div id="ctl">
 <button data-a="size" data-v="-10">&minus;&minus;</button><button data-a="size" data-v="-1">&minus;</button>
 <button data-a="size" data-v="1">+</button><button data-a="size" data-v="10">++</button>
 <button data-a="x" data-v="-1">&larr;</button><button data-a="x" data-v="1">&rarr;</button>
 <button data-a="y" data-v="-1">&uarr;</button><button data-a="y" data-v="1">&darr;</button>
 <button id="step">step 1</button>
 <button data-p="/api/align">align</button><button data-p="/api/next">next</button>
 <button data-p="/api/start">start run</button><button data-p="/api/stop">stop</button><button id="hide">done</button>
</div>
<script>
const c = document.getElementById('c'), ctx = c.getContext('2d');
const info = document.getElementById('info'), ctl = document.getElementById('ctl');
let cur = {id: 0, mode: 'align'}, step = 1;
let geo = JSON.parse(localStorage.getItem('fixfold_geo') || 'null');
function size() {
  const d = window.devicePixelRatio || 1;
  c.width = innerWidth * d; c.height = innerHeight * d;
  c.style.width = innerWidth + 'px'; c.style.height = innerHeight + 'px';
  if (!geo) geo = {s: Math.round(Math.min(innerWidth, innerHeight) * 0.8), x: 0, y: 0};
  draw();
}
function draw() {
  const d = window.devicePixelRatio || 1, s = geo.s * d;
  const cx = c.width / 2 + geo.x * d, cy = c.height / 2 + geo.y * d;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
  if (cur.mode === 'align') {
    ctx.strokeStyle = '#000'; ctx.lineWidth = 2 * d;
    ctx.strokeRect(cx - s / 2, cy - s / 2, s, s);
    const m = s / 8;
    ctx.lineWidth = 6 * d;
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      const x = cx + sx * s / 2, y = cy + sy * s / 2;
      ctx.beginPath(); ctx.moveTo(x - sx * m, y); ctx.lineTo(x, y); ctx.lineTo(x, y - sy * m); ctx.stroke();
    }
    ctx.lineWidth = 2 * d;
    ctx.beginPath(); ctx.moveTo(cx - m, cy); ctx.lineTo(cx + m, cy); ctx.moveTo(cx, cy - m); ctx.lineTo(cx, cy + m); ctx.stroke();
  } else {
    const o = document.createElement('canvas'); o.width = 28; o.height = 28;
    const oc = o.getContext('2d'), im = oc.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = 255 - cur.ink[i];
      im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255;
    }
    oc.putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    const w = s * cur.scale, cell = s / 28;
    ctx.drawImage(o, cx - w / 2 + cur.dx * cell, cy - w / 2 + cur.dy * cell, w, w);
  }
  info.textContent = ctl.style.display === 'none' ? '' : cur.mode + ' ' + cur.id + ', square ' + geo.s + ' px';
}
function save() { localStorage.setItem('fixfold_geo', JSON.stringify(geo)); draw(); }
async function poll() {
  for (;;) {
    try {
      const r = await fetch('/api/current?after=' + cur.id, {cache: 'no-store'});
      const n = await r.json();
      if (n.id !== cur.id) {
        cur = n; draw();
        requestAnimationFrame(() => requestAnimationFrame(() =>
          fetch('/api/shown', {method: 'POST', body: JSON.stringify({id: cur.id})})));
      }
    } catch (e) { await new Promise(res => setTimeout(res, 1000)); }
  }
}
ctl.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.a) { geo[b.dataset.a === 'size' ? 's' : b.dataset.a] += step * Number(b.dataset.v); save(); }
  if (b.dataset.p) fetch(b.dataset.p, {method: 'POST'});
});
document.getElementById('step').onclick = e => { step = step === 1 ? 10 : 1; e.target.textContent = 'step ' + step; };
document.getElementById('hide').onclick = () => { ctl.style.display = 'none'; draw(); };
document.getElementById('corner').onclick = () => { ctl.style.display = 'flex'; draw(); };
if (navigator.wakeLock) navigator.wakeLock.request('screen').catch(() => {});
addEventListener('resize', size);
size(); poll();
</script></body></html>
"""

VIEW = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>fixfold bench: camera</title>
<style>body { font: 16px sans-serif; margin: 16px; } img { width: 384px; height: 384px;
image-rendering: pixelated; border: 1px solid #888; } pre { font-size: 18px; }</style></head><body>
<p>The camera's region (96x96, what pi_webcam looks at): the phone's square should fill it.</p>
<p style="float: right; text-align: center">the phone's page:<br><img src="/qr.png" style="width: 232px; height: 232px; border: 0"><br><span id="u"></span></p>
<img id="v"><pre id="e" style="color: #b00"></pre><pre id="s"></pre>
<button onclick="fetch('/api/start', {method: 'POST'})">start run</button>
<button onclick="fetch('/api/stop', {method: 'POST'})">stop run</button>
<button onclick="fetch('/api/next', {method: 'POST'})">next digit</button>
<button onclick="fetch('/api/align', {method: 'POST'})">align</button>
<script>
fetch('/api/state').then(r => r.json()).then(s => document.getElementById('u').textContent = s.url);
setInterval(async () => {
  document.getElementById('v').src = '/view.png?t=' + Date.now();
  const s = await (await fetch('/api/state')).json();
  document.getElementById('e').textContent = s.edge === null ? '' : s.edge > 0.05 ?
    'The edge of the region is not white (' + Math.round(100 * s.edge) + ' % dark): move the phone so that its screen fills the region.' : '';
  document.getElementById('s').textContent = 'last: ' + s.last + '\\nphone: ' + s.mode + ' ' + s.current +
    (s.shown === s.current ? ' (shown)' : '') + '\\nrun: ' + s.run;
}, 250);
</script></body></html>
"""


def handler(bench, args):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self.send(PAGE, "text/html; charset=utf-8")
            if u.path == "/view":
                return self.send(VIEW, "text/html; charset=utf-8")
            if u.path == "/api/current":
                after = int(parse_qs(u.query).get("after", ["-1"])[0])
                with bench.cond:
                    bench.cond.wait_for(lambda: bench.id != after, timeout=10)
                    return self.send(bench.current())
            if u.path == "/api/state":
                with bench.cond:
                    last = bench.lines[-1][1] if bench.lines else ""
                    pgm = read_pgm(bench.view) if bench.view else None
                    edge = round(edge_check(pgm), 3) if pgm else None
                    return self.send({"mode": bench.mode, "current": bench.id, "shown": bench.shown, "url": bench.url,
                                      "edge": edge,
                                      "run": bench.run, "last": last, "camera": bench.camera is not None})
            if u.path == "/qr.png":
                return self.send(qr_png(bench.url), "image/png")
            if u.path == "/view.png":
                p = read_pgm(bench.view) if bench.view else None
                if not p:
                    return self.send(png_gray(1, 1, b"\x80"), "image/png")
                return self.send(png_gray(*p), "image/png")
            self.send({"error": "not found"}, code=404)

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if u.path == "/api/shown":
                with bench.cond:
                    bench.shown = max(bench.shown, int(body.get("id", -1)))
                    bench.cond.notify_all()
                return self.send({"ok": True})
            if u.path == "/api/stop":
                bench.stop = True
                return self.send({"ok": True})
            if bench.running and u.path in ("/api/next", "/api/align", "/api/start"):
                return self.send({"error": "a run is going on"}, code=409)
            if u.path == "/api/next":
                item = bench.plan[bench.next_manual % len(bench.plan)]
                bench.next_manual += 1
                return self.send({"id": bench.set_item(item)})
            if u.path == "/api/align":
                return self.send({"id": bench.align()})
            if u.path == "/api/start":
                if not bench.camera:
                    return self.send({"error": "no camera (--camera)"}, code=409)
                bench.running = True

                def go():
                    try:
                        measure(bench, args.frames, args.settle, args.results)
                    finally:
                        bench.running = False
                threading.Thread(target=go, daemon=True).start()
                return self.send({"ok": True})
            self.send({"error": "not found"}, code=404)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--golden", default=str(ROOT / "build/cnn_golden.txt"), help="golden file with MNIST images")
    ap.add_argument("--mnist", help="MNIST CSV (label, 784 pixels) instead of the golden file")
    ap.add_argument("--n", type=int, help="digits in the list (default: all of the golden file, 100 of a CSV)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plain", action="store_true", help="no random shift and scale")
    ap.add_argument("--camera", help="run pi_webcam on this camera (e.g. /dev/video0)")
    ap.add_argument("--pi-webcam", default=str(ROOT / "build/pi_webcam/pi_webcam"))
    ap.add_argument("--zoom", type=int, help="pi_webcam -z: the region is F*96 camera pixels wide (2: 192)")
    ap.add_argument("--frames", type=int, default=5, help="results per digit")
    ap.add_argument("--settle", type=float, default=0.5, help="seconds after the phone shows a digit")
    ap.add_argument("--results", default=str(ROOT / "build/pi_webcam/bench.csv"))
    args = ap.parse_args()

    images = csv_images(args.mnist) if args.mnist else golden_images(args.golden)
    if not images:
        sys.exit("no MNIST images found")
    rng = random.Random(args.seed)
    n = args.n or (len(images) if not args.mnist else 100)
    order = list(range(len(images))) if n <= len(images) and not args.mnist else [rng.randrange(len(images)) for _ in range(n)]
    plan = []
    for i in order[:n]:
        if args.plain:
            plan.append((i, 0.0, 0.0, 1.0))
        else:
            plan.append((i, round(rng.uniform(-4, 4), 1) + 0.0, round(rng.uniform(-4, 4), 1) + 0.0,
                         round(rng.uniform(0.7, 1.3), 2)))
    bench = Bench(images, plan)

    if args.camera:
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
        bench.view = os.path.join(tempfile.mkdtemp(prefix="fixfold-bench-"), "view.pgm")
        bench.camera = subprocess.Popen([args.pi_webcam, "-a", "-d", args.camera, "-v", bench.view]
                                        + (["-z", str(args.zoom)] if args.zoom else []),
                                        stdout=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=read_camera, args=(bench,), daemon=True).start()

    srv = ThreadingHTTPServer(("", args.port), handler(bench, args))
    srv.daemon_threads = True
    bench.url = f"http://{lan_address()}:{args.port}/"
    print(qr_text(bench.url))
    print(f"phone: {bench.url}   camera view: http://localhost:{args.port}/view"
          f"   ({len(plan)} digits from {args.mnist or args.golden}{', camera ' + args.camera if args.camera else ''})",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if bench.camera:
            bench.camera.terminate()
            bench.camera.wait()


if __name__ == "__main__":
    main()
