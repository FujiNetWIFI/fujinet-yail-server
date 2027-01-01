"""The machine modes ("format c64-hires" ...): the layout of the bytes against FujiNet's own
converter, the pictures by reading the bytes back, then through a session."""
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from test_format import packets
from test_server_commands import TEST_IMAGE, gen_config, run_session  # noqa: F401 (gen_config is a fixture)
from yail import modes
from yail.format import METHODS, FormatError, convert, fit, parse_format
from yail.modes import APPLE2, APPLE2_DOTS, ATARI, ATARI_GREYS, C64, MODES
from yail.protocol import IMAGE_BLOCK, INFO_BLOCK, PALETTE_BLOCK

GOLDEN = Path(__file__).resolve().parent / "golden" / "modes"
GREY = ("atari-gr8", "atari-gr9", "apple2-hgr", "apple2-dhgr-mono")


def packed(data, width, bits):
    """Rows of packed dots -> rows of dot values."""
    a = np.frombuffer(data, np.uint8).reshape(-1, width * bits // 8)
    dots = [a >> (8 - bits * (i + 1)) & (1 << bits) - 1 for i in range(8 // bits)]
    return np.stack(dots, 2).reshape(len(a), width)


def apple_dots(data, banks):
    """Apple pages -> 192 rows of dots, as the screen shows them from left to right."""
    pages = np.frombuffer(data, np.uint8).reshape(banks, 8192)
    rows = []
    for y in range(192):
        at = (y & 7) * 1024 + (y >> 3 & 7) * 128 + (y >> 6) * 40
        line = np.stack([pages[bank, at:at + 40] for bank in range(banks)], 1).ravel()   # aux, main, aux ...
        assert not (line & 0x80).any()
        rows.append((line[:, None] >> np.arange(7) & 1).ravel())
    return np.array(rows)


def shown(name, data):
    """The bytes of a mode -> the picture the machine shows: rows of dots of red, green, blue."""
    grey = lambda values: np.repeat(np.asarray(values, np.uint8)[..., None], 3, -1)
    if name == "atari-gr8":
        return grey(packed(data, 320, 1) * 255)
    if name == "atari-gr9":
        return grey(np.array(ATARI_GREYS)[packed(data, 80, 4)])
    if name in ("atari-gr10", "atari-gr15"):
        count, bits = (9, 4) if name == "atari-gr10" else (4, 2)
        values = packed(data[count:], MODES[name].width, bits)
        assert values.max() < count and not any(r & 1 for r in data[:count])
        return ATARI[list(data[:count])][values]
    if name == "atari-vbxe":
        registers = np.frombuffer(data[:768], np.uint8)
        assert not (registers & 1).any()
        return ((registers & 0xFE) | (registers >> 7)).reshape(256, 3)[np.frombuffer(data[768:], np.uint8).reshape(192, 320)]
    if name == "c64-hires":
        bitmap = np.frombuffer(data[:8000], np.uint8).reshape(25, 40, 8).transpose(0, 2, 1).reshape(200, 40)
        screen = np.frombuffer(data[8000:], np.uint8).reshape(25, 40).repeat(8, 0).repeat(8, 1)
        return C64[np.where(np.unpackbits(bitmap, axis=1) == 1, screen >> 4, screen & 15)]
    if name == "apple2-hgr":
        return grey(apple_dots(data, 1) * 255)
    if name == "apple2-dhgr-mono":
        return grey(apple_dots(data, 2) * 255)
    if name == "apple2-dhgr":
        four = (apple_dots(data, 2).reshape(192, 140, 4) << np.arange(4)).sum(2)
        return APPLE2[np.argsort(APPLE2_DOTS)[four]]
    raise KeyError(name)


def make(name, picture, method="none"):
    """The mode's bytes from a picture that has the screen's size already."""
    return getattr(modes, MODES[name].make)(picture.convert("L" if name in GREY else "RGB"), method, False)


# ----- the layout: the same bytes as FujiNet's converter -----------------------

@pytest.mark.parametrize("name", [n for n in MODES if n not in ("atari-vbxe", "c64-hires")])
def test_the_bytes_are_fujinets(name):
    assert make(name, Image.open(GOLDEN / (name + ".png"))) == (GOLDEN / (name + ".bin")).read_bytes()


def test_c64_shows_what_fujinets_bytes_show():
    """The two colours of a cell are chosen here in a way of this server's own, so what is compared
    is the picture: here the same dot for dot, since every cell of it has just two colours."""
    picture = Image.open(GOLDEN / "c64-hires.png")
    mine, theirs = make("c64-hires", picture), (GOLDEN / "c64-hires.bin").read_bytes()
    assert len(mine) == len(theirs) == 9000
    assert (shown("c64-hires", mine) == shown("c64-hires", theirs)).all()


def test_vbxe_against_fujinets_bytes():
    """FujiNet puts the 256 colours in another order and rounds them a little, so here the bytes
    differ: the size, the registers' form and the picture they show are what is the same."""
    picture = np.asarray(Image.open(GOLDEN / "atari-vbxe.png")).astype(int)
    theirs, mine = (GOLDEN / "atari-vbxe.bin").read_bytes(), make("atari-vbxe", Image.open(GOLDEN / "atari-vbxe.png"))
    assert len(mine) == len(theirs) == 62208
    assert abs(shown("atari-vbxe", theirs) - picture).max() <= 8
    assert (shown("atari-vbxe", mine) == picture).all()


@pytest.mark.parametrize("name", [n for n in MODES if n != "atari-vbxe"])
def test_reading_fujinets_bytes_back(name):
    """The reader of these tests is right: it makes the picture again from FujiNet's bytes."""
    assert (shown(name, (GOLDEN / (name + ".bin")).read_bytes()) == np.asarray(Image.open(GOLDEN / (name + ".png")))).all()


# ----- the pictures ------------------------------------------------------------

def parts(rgb, wide):
    """The mean colour of each part of about 24 x 24 dots as high as wide."""
    h, w, _ = rgb.shape
    across = max(1, round(24 / wide))
    rgb = rgb[:h - h % 24, :w - w % across].astype(float)
    return rgb.reshape(h // 24, 24, w // across, across, 3).mean((1, 3))


@pytest.mark.parametrize("name", MODES)
@pytest.mark.parametrize("method", METHODS)
def test_the_picture_is_kept(name, method):
    """Read back, every part of the screen has about the brightness and colour it had."""
    mode = MODES[name]
    x, y = np.meshgrid(np.linspace(0, 1, 400), np.linspace(0, 1, 300))
    rgb = np.stack([255 * x, 255 * y, 255 * (1 - x) * (1 - y)], 2).astype(np.uint8)
    data = convert(Image.fromarray(rgb), parse_format(name + "x" + method))[0]
    assert len(data) == mode.size
    wide = mode.pixel[0] / mode.pixel[1]
    stretched = ImageOps.autocontrast(Image.fromarray(rgb), cutoff=1, preserve_tone=True)   # (as the modes do)
    want, around = fit(stretched, mode.width, mode.height, wide, "L" if name in GREY else "RGB")
    want = np.asarray(want.convert("RGB"))
    got = shown(name, data)
    assert got.shape == want.shape
    off = np.abs(parts(got, wide) - parts(want, wide))
    # How far off a part may be on average, and the worst twentieth of the parts. The picture has
    # every colour there is, so a screen of few colours cannot come near; FujiNet's own converter
    # is as far off on it (measured: gr10 10 and 38, gr15 22 and 66, c64 37 and 101, dhgr 6 and 24).
    if name == "atari-gr9":
        mean, worst = 5, 10
    elif name in GREY:
        mean, worst = {"none": (95, 135), "Atkinson": (14, 32)}.get(method, (3, 6))   # (none: black or white only)
    else:
        mean, worst = {"atari-gr10": (24, 62), "atari-gr15": (42, 125), "atari-vbxe": (3, 6),
                       "c64-hires": (45, 120), "apple2-dhgr": (30, 72)}[name]
    assert off.mean() < mean and np.percentile(off, 95) < worst, (off.mean(), np.percentile(off, 95))


def test_a_cell_has_two_colours_and_flat_ones_stay_flat():
    picture = Image.fromarray(C64[np.arange(16).repeat(20)][None].repeat(200, 0))   # 16 stripes of 20 dots
    for method in ("FloydSteinberg", "Atkinson", "Bayer8", "none"):
        got = shown("c64-hires", make("c64-hires", picture, method))
        assert (got == np.asarray(picture)).all(), method


def test_the_dots_of_a_wide_screen_keep_the_shape():
    square = Image.new("RGB", (300, 300), "white")
    for name, across in (("atari-gr9", 48), ("atari-gr15", 96), ("c64-hires", 213), ("apple2-hgr", 223),
                         ("apple2-dhgr", 112), ("apple2-dhgr-mono", 447)):
        got = shown(name, convert(square, parse_format(name + "xnone"))[0])
        lit = np.flatnonzero(got[96].sum(1) > 300)
        assert abs(len(lit) - across) <= 2 and got[0].sum() > 0, (name, len(lit))


# ----- the words, and through a session ------------------------------------------

def test_words():
    f = parse_format("atari-vbxe")                        # (an x in the name)
    assert (f.mode, f.width, f.height, f.bits, f.method, f.image_bytes) == ("atari-vbxe", 320, 192, 0, "FloydSteinberg", 62208)
    assert parse_format("C64-HiresxAtkinson").method == "Atkinson"
    assert parse_format("apple2-dhgr-monoxnone").mode == "apple2-dhgr-mono"
    for bad in ("c64", "c64-hiresx", "c64-hiresxpalette", "atari-gr8xinvert", "atari-vbxexBurkesxSierra",
                "apple2-hgr@1", "c64-hires-multi", "atari-gr9xwide4"):
        with pytest.raises(FormatError):
            parse_format(bad)


def test_through_a_session(gen_config):
    asks = b"format c64-hires files\nformat apple2-dhgrxAtkinson\npicture 1\nformat 320x200@1\npicture 1\nquit\n"
    got = packets(run_session(asks, gen_config, [TEST_IMAGE]))
    infos = [struct.unpack("<HHHHBB", b[INFO_BLOCK]) for _, b in got]
    assert infos == [(1, 1, 320, 200, 0, 0), (1, 1, 140, 192, 0, 0), (1, 1, 320, 200, 1, 0)]
    assert [len(b[IMAGE_BLOCK]) for _, b in got] == [9000, 16384, 8000]
    assert not any(PALETTE_BLOCK in b for _, b in got)
    assert all(v == (1, 5, 0) for v, _ in got)


def test_query_modes(gen_config):
    def lines(asks):
        return run_session(asks, gen_config).decode().split("\r\n")[:-2]

    assert "modes" in lines(b"query")
    assert lines(b"query modes") == ["%s;%d;%d;%d" % (m.name, m.width, m.height, m.size) for m in MODES.values()]
    assert [line.split(";")[0] for line in lines(b"query modes c64")] == ["c64-hires"]
    assert len(lines(b"query modes atari")) == 5 and len(lines(b"query modes Apple2")) == 3
    assert run_session(b"query modes atari quit", gen_config).endswith(b";7684\r\natari-vbxe;320;192;62208\r\n\r\n")
    assert run_session(b"query modes bogus-word", gen_config).endswith(b"\r\n\r\nOK: ACK!\r\n")   # not a machine: the next command
