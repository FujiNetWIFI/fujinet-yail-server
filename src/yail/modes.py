"""Screens with rules of their own: "format NAME[xMETHOD]", and what "query modes" answers.

The names and the layout of the bytes are those of FujiNet's own converter (fujinet-firmware,
lib/image; its README says what each reply holds), so a client can take a picture from either.
The dots themselves are not the same as FujiNet's: the picture is read, fitted and dithered here.

  atari-gr8         320 x 192, 1 bit a dot, 1 = white                                   7680 bytes
  atari-gr9         80 x 192, 4 bits a dot: the Atari's 16 greys                        7680
  atari-gr10        80 x 192: 9 colour registers, then 4 bits a dot (0 to 8)            7689
  atari-gr15        160 x 192: 4 colour registers, then 2 bits a dot                    7684
  atari-vbxe        320 x 192: 256 x (red, green, blue) of 7 bits in bits 7-1, then a byte a dot   62208
  c64-hires         320 x 200: the bitmap (8000), then screen RAM (1000), two colours a cell        9000
  apple2-hgr        280 x 192, black and white: one page for $2000                      8192
  apple2-dhgr       140 x 192, 16 colours: the aux page, then the main page             16384
  apple2-dhgr-mono  560 x 192, black and white: the aux page, then the main page        16384
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from yail.format import DIFFUSION, EYE, ORDERED, _bayer, dither, dither_colours, fit, flatten, pack
from yail.imaging import GR10_CHROMA_WEIGHT, _to_ycc

# 256 colours as atari800 shows them; the same table as FujiNet's kAtariRGB
ATARI = np.frombuffer((Path(__file__).parent / "atari_ntsc.act").read_bytes(), np.uint8).reshape(256, 3)
ATARI_GREYS = [int(v) for v in ATARI[:16, 0]]             # hue 0: 0, 28, 57 ... 255, 255
C64 = np.array([(0, 0, 0), (255, 255, 255), (129, 51, 56), (117, 206, 200), (142, 60, 151), (86, 172, 77),
                (46, 44, 155), (237, 241, 113), (142, 80, 41), (85, 56, 0), (196, 108, 113), (74, 74, 74),
                (123, 123, 123), (169, 255, 159), (112, 109, 235), (178, 178, 178)], np.uint8)   # Colodore's
APPLE2 = np.array([(0x00, 0x00, 0x00), (0x9D, 0x09, 0x66), (0x2A, 0x2A, 0xE5), (0xC7, 0x34, 0xFF),
                   (0x00, 0x80, 0x00), (0x80, 0x80, 0x80), (0x0D, 0xA1, 0xFF), (0xAA, 0xAA, 0xFF),
                   (0x55, 0x55, 0x00), (0xF2, 0x5E, 0x00), (0xC0, 0xC0, 0xC0), (0xFF, 0x89, 0xE5),
                   (0x38, 0xCB, 0x00), (0xD5, 0xD5, 0x1A), (0x62, 0xF6, 0x99), (0xFF, 0xFF, 0xFF)], np.uint8)
# the four dots of each of the 16 colours, dot 0 in bit 0: the colour number turned by one bit
APPLE2_DOTS = np.array([n >> 1 | (n & 1) << 3 for n in range(16)], np.uint8)
MONO_DOTS = np.array([0, 1], np.uint8)


@dataclass(frozen=True)
class Mode:
    name: str
    width: int
    height: int
    pixel: tuple                                          # a dot is this wide and this high
    size: int                                             # bytes of the reply
    make: str                                             # the function here that makes it

    @property
    def machine(self):
        return self.name.split("-")[0]


MODES = {m.name: m for m in (
    Mode("atari-gr8", 320, 192, (1, 1), 7680, "_gr8"),
    Mode("atari-gr9", 80, 192, (4, 1), 7680, "_gr9"),
    Mode("atari-gr10", 80, 192, (4, 1), 7689, "_gr10"),
    Mode("atari-gr15", 160, 192, (2, 1), 7684, "_gr15"),
    Mode("atari-vbxe", 320, 192, (1, 1), 62208, "_vbxe"),
    Mode("c64-hires", 320, 200, (15, 16), 9000, "_c64"),
    Mode("apple2-hgr", 280, 192, (55, 64), 8192, "_hgr"),
    Mode("apple2-dhgr", 140, 192, (55, 32), 16384, "_dhgr"),
    Mode("apple2-dhgr-mono", 560, 192, (55, 128), 16384, "_dhgr_mono"),
)}
MACHINES = sorted({m.machine for m in MODES.values()})


def find(text):
    """-> (the mode whose name `text` starts with, the rest of the text), or (None, text)"""
    for name in sorted(MODES, key=len, reverse=True):     # (atari-vbxe has an x in it: names first, words after)
        if text == name or text.startswith(name + "x"):
            return MODES[name], text[len(name):]
    return None, text


def convert(image, mode, method):
    """A picture -> the bytes the screen `mode` takes."""
    kind = "L" if mode.make in ("_gr8", "_gr9", "_hgr", "_dhgr_mono") else "RGB"
    # With so few colours a picture needs all the room between dark and light there is (FujiNet's
    # converter stretches it too): the darkest and the lightest hundredth go to black and white.
    image = flatten(image).convert("RGB")
    image.thumbnail((1280, 1280))
    image = ImageOps.autocontrast(image, cutoff=1, preserve_tone=True)
    fitted, around = fit(image, mode.width, mode.height, mode.pixel[0] / mode.pixel[1], kind)
    data = globals()[mode.make](fitted, method, around)
    assert len(data) == mode.size, (mode.name, len(data))
    return data


def query_lines(words):
    """"query modes [MACHINE]": name;width;height;bytes"""
    return ["%s;%d;%d;%d" % (m.name, m.width, m.height, m.size) for m in MODES.values()
            if not words or m.machine == words[0].lower()]


# ----- greys ---------------------------------------------------------------

def dither_levels(grey, levels, method):
    """grey: rows of 0-255; levels: the greys a screen has, rising -> rows of indexes into them"""
    values = np.array(levels, float)
    nearest = np.abs(np.arange(256)[:, None] - values[None, :]).argmin(1).astype(np.uint8)   # (the first of two equal)
    if method == "none":
        return nearest[np.clip(np.rint(grey), 0, 255).astype(int)]
    if method in ORDERED:
        steps = np.unique(values)
        first = np.array([levels.index(v) for v in steps], np.uint8)
        n = ORDERED[method]
        h, w = grey.shape
        limit = np.tile(_bayer(n), (h // n + 1, w // n + 1))[:h, :w]
        low = np.clip(np.searchsorted(steps, grey, "right") - 1, 0, len(steps) - 2)
        part = (grey - steps[low]) / (steps[low + 1] - steps[low])
        return first[low + (part > limit)]
    divisor, parts = DIFFUSION[method]
    parts = [(dx, dy, part / divisor) for dx, dy, part in parts]
    h, w = grey.shape
    pad = 2
    rows = [[0.0] * (w + 2 * pad) for _ in range(h + pad)]
    for y in range(h):
        rows[y][pad:pad + w] = grey[y].tolist()
    table, shown = nearest.tolist(), values.tolist()
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        near = [(rows[y + dy], dx, part) for dx, dy, part in parts]
        row, line = rows[y], []
        for x in range(pad, pad + w):
            v = row[x]
            k = table[0 if v < 0 else 255 if v > 255 else int(v + 0.5)]
            line.append(k)
            error = v - shown[k]
            if error:
                for r, dx, part in near:
                    r[x + dx] += error * part
        out[y] = line
    return out


def _gr8(image, method, around):
    return pack(dither(np.asarray(image, float), 2, method), 1)


def _gr9(image, method, around):
    return pack(dither_levels(np.asarray(image, float), ATARI_GREYS, method), 4)


# ----- colours -------------------------------------------------------------

def _nearest_register(colour, offered):
    """The one of the offered Atari colours (as _to_ycc gives them) that looks most like `colour`."""
    d = offered - _to_ycc(colour)
    return int((d[:, 0] ** 2 + GR10_CHROMA_WEIGHT * (d[:, 1] ** 2 + d[:, 2] ** 2)).argmin())


def _far(a, b):
    """How far two colours are apart (squared), red, green and blue counted as the eye does."""
    return (((np.asarray(a, float) - np.asarray(b, float)) ** 2) * EYE).sum(-1)


def choose_registers(image, count, around):
    """The `count` Atari colour registers a picture is best shown with, the darkest first.
    Only the even ones are offered: outside GTIA mode 9 the lowest bit of a register does nothing."""
    offered = _to_ycc(ATARI[::2])
    found = image.quantize(max(16, 4 * count), method=Image.MEDIANCUT)
    colours = np.array(found.getpalette() or [], np.uint8).reshape(-1, 3)
    often = np.bincount(np.asarray(found).ravel(), minlength=len(colours))[:len(colours)]
    dots = {}                                             # register: how many dots are nearest to it
    for colour, n in zip(colours, often):
        if n:
            register = 2 * _nearest_register(colour, offered)
            dots[register] = dots.get(register, 0) + int(n)
    # Dithering mixes the colours it has, so they should lie far apart: the most used one first,
    # then each time the one farthest from those taken, a much used one before a rare one.
    picks = [0] if around else []                         # (the black around the picture)
    dots.pop(0, None) if around else None
    while dots and len(picks) < count:
        def worth(register):
            if not picks:
                return dots[register]
            return float(_far(ATARI[picks], ATARI[register]).min()) * dots[register] ** 0.25
        best = max(sorted(dots), key=worth)
        picks.append(best)
        del dots[best]
    picks += [0] * (count - len(picks))
    return sorted(picks, key=lambda r: float(_to_ycc(ATARI[r])[0]))   # by brightness


def _registers(image, method, around, count, bits):
    registers = choose_registers(image, count, around)
    dots = dither_colours(np.asarray(image, float), ATARI[registers], method)
    return bytes(registers) + pack(dots, bits)


def _gr10(image, method, around):
    return _registers(image, method, around, 9, 4)


def _gr15(image, method, around):
    return _registers(image, method, around, 4, 2)


def _vbxe(image, method, around):
    found = np.array(image.quantize(256, method=Image.MEDIANCUT).getpalette() or [], np.uint32)[:768]
    registers = (np.rint(found * 127 / 255).astype(np.uint8) << 1)     # 7 bits, in bits 7 to 1
    shown = (registers & 0xFE) | (registers >> 7)                      # (the chip shows bit 7 in the place of bit 0)
    dots = dither_colours(np.asarray(image, float), shown.reshape(-1, 3), method)
    return registers.tobytes().ljust(768, b"\0") + dots.tobytes()


# ----- Apple II: 7 dots a byte, the lines not in order -----------------------

def apple_pages(values, patterns, banks):
    """values: rows of dot values; patterns: the dots of each value, the left one in bit 0 ->
    one page (hi-res) or the aux page and then the main page (double hi-res), their dots taking turns by bytes."""
    per = int(patterns.max()).bit_length() if patterns.max() > 1 else 1
    dots = (patterns[values][..., None] >> np.arange(per) & 1).reshape(len(values), -1)
    row = (dots.reshape(len(values), banks * 40, 7) << np.arange(7)).sum(2).astype(np.uint8)
    frame = np.zeros(banks * 8192, np.uint8)
    for y in range(len(values)):
        at = (y & 7) << 10 | (y >> 3 & 7) << 7 | (y >> 6) * 40
        for bank in range(banks):
            frame[bank * 8192 + at:bank * 8192 + at + 40] = row[y, bank::banks]
    return frame.tobytes()


def _hgr(image, method, around):
    return apple_pages(dither(np.asarray(image, float), 2, method), MONO_DOTS, 1)


def _dhgr_mono(image, method, around):
    return apple_pages(dither(np.asarray(image, float), 2, method), MONO_DOTS, 2)


def _dhgr(image, method, around):
    return apple_pages(dither_colours(np.asarray(image, float), APPLE2, method), APPLE2_DOTS, 2)


# ----- C64: two colours for each cell of 8 x 8 dots --------------------------

def c64_pairs(rgb, mix):
    """The two colours of each cell. The dots of a cell are parted into a darker and a lighter
    group, the groups moved until each dot is with the group it is nearest to, and each group
    gets the C64 colour nearest its mean. If both get the same one and the method mixes colours
    (mix), the second is the colour that, mixed with the first, comes nearest the cell's mean.
    -> rows of cells of (first, second), first <= second"""
    h, w, _ = rgb.shape
    cells = rgb.reshape(h // 8, 8, w // 8, 8, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 64, 3)
    palette = C64.astype(float)
    light = cells @ np.array([0.299, 0.587, 0.114])
    each = np.arange(len(cells))
    groups = np.stack([cells[each, light.argmin(1)], cells[each, light.argmax(1)]], 1)   # cell, group, part
    for _ in range(6):
        nearer = _far(cells, groups[:, 1:2]) < _far(cells, groups[:, 0:1])               # cell, dot: in the lighter group
        for g in (0, 1):
            inside = (nearer == g)[..., None]
            count = inside.sum(1)
            groups[:, g] = np.where(count > 0, (cells * inside).sum(1) / np.maximum(count, 1), groups[:, g])
    pairs = _far(groups[:, :, None, :], palette).argmin(2)                               # cell, group -> colour
    if mix:
        mean = cells.mean(1)
        first = palette[pairs[:, 0]]
        line = palette[None, :, :] - first[:, None, :]                                   # cell, colour, part
        length = (line ** 2 * EYE).sum(2)
        along = np.clip((((mean - first)[:, None, :] * line) * EYE).sum(2) / np.where(length == 0, 1, length), 0, 1)
        off = _far(mean[:, None, :], first[:, None, :] + along[..., None] * line)
        best = off.argmin(1)
        better = (pairs[:, 0] == pairs[:, 1]) & (off[each, best] < 0.5 * _far(mean, first))
        pairs[better, 1] = best[better]
    return np.sort(pairs, 1).astype(np.uint8).reshape(h // 8, w // 8, 2)


def c64_bits(rgb, pairs, method):
    """-> rows of dots: True where the cell's first colour is shown"""
    h, w, _ = rgb.shape
    first = pairs[..., 0].repeat(8, 0).repeat(8, 1)
    second = pairs[..., 1].repeat(8, 0).repeat(8, 1)
    palette = C64.astype(float)
    if method == "none":
        return _far(rgb, palette[first]) <= _far(rgb, palette[second])
    if method in ORDERED:                                   # how far a dot is on the way from the first to the second
        a, line = palette[first], palette[second] - palette[first]
        length = (line ** 2 * EYE).sum(2)
        along = (((rgb - a) * line) * EYE).sum(2) / np.where(length == 0, 1, length)
        n = ORDERED[method]
        return ~((along > np.tile(_bayer(n), (h // n + 1, w // n + 1))[:h, :w]) & (length != 0))
    divisor, parts = DIFFUSION[method]
    parts = [(dx, dy, part / divisor) for dx, dy, part in parts]
    pad = 2
    rows = [[[0.0] * (w + 2 * pad) for _ in range(h + pad)] for _ in range(3)]
    for c in range(3):
        for y in range(h):
            rows[c][y][pad:pad + w] = rgb[y, :, c].tolist()
    shown = palette.tolist()
    first, second = first.tolist(), second.tolist()
    wr, wg, wb = EYE
    red, green, blue = rows
    out = np.empty((h, w), bool)
    for y in range(h):
        near = [(red[y + dy], green[y + dy], blue[y + dy], dx, part) for dx, dy, part in parts]
        r_row, g_row, b_row, f_row, s_row, line = red[y], green[y], blue[y], first[y], second[y], []
        for x in range(w):
            r, g, b = r_row[x + pad], g_row[x + pad], b_row[x + pad]
            r = -64.0 if r < -64 else 319.0 if r > 319 else r      # (so that an error cannot pile up)
            g = -64.0 if g < -64 else 319.0 if g > 319 else g
            b = -64.0 if b < -64 else 319.0 if b > 319 else b
            fr, fg, fb = shown[f_row[x]]
            sr, sg, sb = shown[s_row[x]]
            is_first = (wr * (r - fr) ** 2 + wg * (g - fg) ** 2 + wb * (b - fb) ** 2
                        <= wr * (r - sr) ** 2 + wg * (g - sg) ** 2 + wb * (b - sb) ** 2)
            line.append(is_first)
            er, eg, eb = (r - fr, g - fg, b - fb) if is_first else (r - sr, g - sg, b - sb)
            for rr, gg, bb, dx, part in near:
                rr[x + pad + dx] += er * part
                gg[x + pad + dx] += eg * part
                bb[x + pad + dx] += eb * part
        out[y] = line
    return out


def _c64(image, method, around):
    rgb = np.asarray(image, float)
    pairs = c64_pairs(rgb, mix=method != "none")
    bits = c64_bits(rgb, pairs, method)
    by_rows = np.packbits(bits, axis=1)                                # 200 rows of 40 bytes
    bitmap = by_rows.reshape(25, 8, 40).transpose(0, 2, 1)             # a cell after the other, 8 bytes each
    screen = pairs[..., 0] << 4 | pairs[..., 1]                        # high: the colour of a 1, low: of a 0
    return bitmap.tobytes() + screen.astype(np.uint8).tobytes()
