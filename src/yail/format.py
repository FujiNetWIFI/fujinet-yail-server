"""Pictures in the form a client asks for: "format WxH@BITS[xWORD...]", and what "query" answers.

BITS: 1, 2, 4 or 8 for each dot.  WORDs, in any order, large or small letters:
  a dither method (METHODS below; left out: FloydSteinberg)
  palette   each dot is an index into the palette, which is sent before the picture: its best 2**BITS colours.  Without
            it: that many even steps of grey, 0 = black
  skip0     with palette: index 0 is not used (black in the palette), as VBXE needs it
  invert    greys the other way round, 0 = white
  wide2, wide4   a dot is that many times as wide as high (Atari GR.15 and GR.9)
Examples: 320x200@1xFloydSteinberg, 320x200@8xpalette, 320x200@4, 304x168@1xAtkinsonxinvert
Dots are packed, the left one in the highest bits; each row starts on a new byte.
"""
import re
import struct
from dataclasses import dataclass

import numpy as np
from PIL import Image

from yail.protocol import IMAGE_BLOCK, INFO_BLOCK, PALETTE_BLOCK, VERSION_V15

MAX_W, MAX_H = 640, 480

# error diffusion: what the error is divided by, and for each neighbour (dots right, rows down, its part)
DIFFUSION = {
    "FloydSteinberg": (16, ((1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1))),
    "Atkinson": (8, ((1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1))),
    "JarvisJudiceNinke": (48, ((1, 0, 7), (2, 0, 5), (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
                               (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1))),
    "Stucki": (42, ((1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
                    (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1))),
    "Burkes": (32, ((1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2))),
    "Sierra": (32, ((1, 0, 5), (2, 0, 3), (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4), (2, 1, 2),
                    (-1, 2, 2), (0, 2, 3), (1, 2, 2))),
}
ORDERED = {"Bayer4": 4, "Bayer8": 8}
METHODS = [*DIFFUSION, *ORDERED, "none"]
PALETTE_METHODS = ["FloydSteinberg", "none"]
_NAMES = {m.lower(): m for m in METHODS}


class FormatError(ValueError):
    pass


@dataclass(frozen=True)
class Format:
    width: int
    height: int
    bits: int
    method: str = "FloydSteinberg"
    palette: bool = False
    invert: bool = False
    wide: int = 1
    skip0: bool = False

    @property
    def image_bytes(self):
        return self.width * self.bits // 8 * self.height


def parse_format(text):
    m = re.fullmatch(r"(\d{1,4})x(\d{1,4})@(\d{1,3})((?:x[a-z0-9]+)*)", text.strip().lower())
    if not m:
        raise FormatError("format: WIDTHxHEIGHT@BITS, as in 320x200@1xFloydSteinberg")
    width, height, bits = (int(v) for v in m.group(1, 2, 3))
    if bits not in (1, 2, 4, 8):
        raise FormatError("format: 1, 2, 4 or 8 bits a dot")
    if not (0 < width <= MAX_W and 0 < height <= MAX_H) or width * bits % 8:
        raise FormatError("format: at most %dx%d, and rows of whole bytes" % (MAX_W, MAX_H))
    method, palette, invert, wide, skip0 = None, False, False, 1, False
    for word in m.group(4).split("x")[1:]:
        if word == "palette":
            palette = True
        elif word == "skip0":
            skip0 = True
        elif word == "invert":
            invert = True
        elif word in ("wide2", "wide4"):
            wide = int(word[4:])
        elif word in _NAMES and method is None:
            method = _NAMES[word]
        else:
            raise FormatError("format: what is %s?" % word)
    method = method or "FloydSteinberg"
    if palette and invert:
        raise FormatError("format: invert is for greys only")
    if skip0 and not palette:
        raise FormatError("format: skip0 is for a palette only")
    if palette and method not in PALETTE_METHODS:
        raise FormatError("format: with a palette only " + " or ".join(PALETTE_METHODS))
    return Format(width, height, bits, method, palette, invert, wide, skip0)


def _fit(image, fmt, mode):
    """The whole picture, as large as it fits, in the middle, black around it."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        white.alpha_composite(image)
        image = white
    image = image.convert(mode)
    seen = fmt.width * fmt.wide                           # the width in dots as high as wide
    scale = min(seen / image.width, fmt.height / image.height)
    w = max(1, min(fmt.width, round(image.width * scale / fmt.wide)))
    h = max(1, min(fmt.height, round(image.height * scale)))
    out = Image.new(mode, (fmt.width, fmt.height))
    out.paste(image.resize((w, h), Image.LANCZOS), ((fmt.width - w) // 2, (fmt.height - h) // 2))
    return out


def _bayer(n):
    m = np.zeros((1, 1))
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (n * n)


def dither(grey, levels, method):
    """grey: rows of 0-255 -> rows of 0 to levels-1"""
    step = 255 / (levels - 1)
    if method in ORDERED:
        n = ORDERED[method]
        h, w = grey.shape
        limit = np.tile(_bayer(n), (h // n + 1, w // n + 1))[:h, :w]
        return np.minimum(np.floor(grey / step + limit), levels - 1).astype(np.uint8)
    if method == "none":
        return np.floor(grey / step + 0.5).astype(np.uint8)
    divisor, parts = DIFFUSION[method]
    h, w = grey.shape
    pad = 2                                               # (so that no neighbour needs a check)
    rows = [[0.0] * (w + 2 * pad) for _ in range(h + pad)]
    for y in range(h):
        rows[y][pad:pad + w] = grey[y].tolist()
    parts = [(dx, dy, part / divisor) for dx, dy, part in parts]
    top = levels - 1
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        near = [(rows[y + dy], dx, part) for dx, dy, part in parts]
        row, line = rows[y], []
        for x in range(pad, pad + w):
            v = row[x]
            k = int(v / step + 0.5) if v > 0 else 0
            if k > top:
                k = top
            line.append(k)
            error = v - k * step
            if error:
                for r, dx, part in near:
                    r[x + dx] += error * part
        out[y] = line
    return out


def pack(values, bits):
    if bits == 8:
        return values.astype(np.uint8).tobytes()
    h, w = values.shape
    per = 8 // bits
    v = values.astype(np.uint8).reshape(h, w // per, per)
    out = np.zeros((h, w // per), np.uint8)
    for i in range(per):
        out |= v[:, :, i] << (8 - bits * (i + 1))
    return out.tobytes()


def convert(image, fmt):
    """-> the picture's bytes, and its palette (3 bytes a colour: red, green, blue) or b"" """
    if fmt.palette:
        n = 1 << fmt.bits
        small = _fit(image, fmt, "RGB")
        best = small.quantize(n - fmt.skip0, method=Image.MEDIANCUT)
        if fmt.method == "none":
            done = small.quantize(palette=best, dither=Image.Dither.NONE)
        else:
            done = small.quantize(palette=best, dither=Image.Dither.FLOYDSTEINBERG)
        colours = bytes(3 * fmt.skip0) + bytes(best.getpalette() or [])[:3 * (n - fmt.skip0)]
        return pack(np.array(done) + fmt.skip0, fmt.bits), colours.ljust(3 * n, b"\0")
    grey = np.asarray(_fit(image, fmt, "L"), dtype=np.float64)
    values = dither(grey, 1 << fmt.bits, fmt.method)
    if fmt.invert:
        values = (1 << fmt.bits) - 1 - values
    return pack(values, fmt.bits), b""


def packet(image, fmt, number=0, count=0):
    """Version 1.5: as 1.4 (1, 4, 0, mode, blocks; a block: type, 4 bytes size, data), with an INFO block first:
    the picture's number and how many there are (0: not numbered), width, height (2 bytes each), bits, 1 = a palette follows."""
    data, palette = convert(image, fmt)
    info = struct.pack("<HHHHBB", number, count, fmt.width, fmt.height, fmt.bits, bool(palette))
    blocks = [(INFO_BLOCK, info)] + ([(PALETTE_BLOCK, palette)] if palette else []) + [(IMAGE_BLOCK, data)]
    return VERSION_V15 + bytes([0, len(blocks)]) + b"".join(struct.pack("<BI", t, len(b)) + b for t, b in blocks)


def query(words, commands):
    """The answer to "query [WORD]": lines, then an empty one."""
    what = words[0].lower() if words else ""
    if what == "":
        lines = ["YAIL 1.5", "commands", "methods", "format"]
    elif what == "commands":
        lines = list(commands)
    elif what == "methods":
        lines = ["%s;%s" % (m, "grey,palette" if m in PALETTE_METHODS else "grey") for m in METHODS]
    elif what == "format":
        lines = ["width;8;%d" % MAX_W, "height;1;%d" % MAX_H, "bits;1,2,4,8", "words;palette,skip0,invert,wide2,wide4"]
    else:
        lines = []                                        # (nothing known: an empty answer)
    return "".join(l + "\r\n" for l in lines + [""]).encode("ascii")
