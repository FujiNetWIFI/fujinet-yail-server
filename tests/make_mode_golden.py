"""Makes tests/golden/modes: a picture for each machine mode and what FujiNet's own converter makes of it.

Not run by the tests. It needs FujiNet's converter (fujinet-firmware, lib/image) built as a
program that reads a picture on stdin, takes the description string as its argument and writes
the reply to stdout:

    python tests/make_mode_golden.py /path/to/that/program

(On the computer these were made on, that program's 25 lines and its build script are kept in
~/Projects.local/yail-fnimage-reference, outside this repository: the server is Python only.)

The pictures have the screen's own size and only colours the screen has, in whole cells and
whole groups of dots, and the converter is asked for "dither=none;contrast=off;fit=fill": so
nothing of the result depends on how a picture is read, fitted or dithered, only on the layout
of the bytes. The files here were made with fujinet-firmware 7941c3d95.
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from yail.modes import APPLE2, ATARI, ATARI_GREYS, C64, MODES  # noqa: E402

HERE = Path(__file__).resolve().parent / "golden" / "modes"


def blocks(rng, colours, width, height, bw, bh):
    """Blocks of bw x bh dots, each of one of the colours."""
    pick = rng.integers(0, len(colours), (height // bh, width // bw))
    return np.asarray(colours, np.uint8)[pick].repeat(bh, 0).repeat(bw, 1)


def pictures():
    rng = np.random.default_rng(6502)
    mono = [(0, 0, 0), (255, 255, 255)]
    yield "atari-gr8", blocks(rng, mono, 320, 192, 1, 1)
    yield "atari-gr9", blocks(rng, [(g, g, g) for g in ATARI_GREYS[:15]], 80, 192, 1, 2)
    yield "atari-gr10", blocks(rng, ATARI[[0, 0x24, 0x48, 0x76, 0x9A, 0xB4, 0xC8, 0x1C, 0x0E]], 80, 192, 2, 4)
    yield "atari-gr15", blocks(rng, ATARI[[0, 0x36, 0x98, 0x0E]], 160, 192, 2, 2)
    seven = (np.arange(128) << 1 | np.arange(128) >> 6).astype(np.uint8)      # the levels VBXE can show
    # (far apart: FujiNet's converter counts colours in steps of 8)
    yield "atari-vbxe", blocks(rng, seven[rng.integers(0, 16, (200, 3)) * 8 + 4], 320, 192, 4, 4)
    cells = np.empty((200, 320, 3), np.uint8)                                # two colours in every cell
    for cy in range(25):
        for cx in range(40):
            two = C64[rng.choice(16, 2, replace=False)]
            cells[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8] = two[rng.integers(0, 2, (8, 8))]
    yield "c64-hires", cells
    yield "apple2-hgr", blocks(rng, mono, 280, 192, 1, 1)
    yield "apple2-dhgr", blocks(rng, APPLE2, 140, 192, 1, 1)
    yield "apple2-dhgr-mono", blocks(rng, mono, 560, 192, 1, 1)


def main(program):
    HERE.mkdir(parents=True, exist_ok=True)
    for name, rgb in pictures():
        assert rgb.shape[:2] == (MODES[name].height, MODES[name].width), name
        png = io.BytesIO()
        Image.fromarray(rgb).save(png, "PNG")
        reply = subprocess.run([program, "format=%s;dither=none;contrast=off;fit=fill" % name],
                               input=png.getvalue(), capture_output=True, check=True).stdout
        assert len(reply) == MODES[name].size, (name, len(reply))
        (HERE / (name + ".png")).write_bytes(png.getvalue())
        (HERE / (name + ".bin")).write_bytes(reply)
        print(name, len(reply))


if __name__ == "__main__":
    main(sys.argv[1])
