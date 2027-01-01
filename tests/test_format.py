""""format", "picture" and "query": the conversion alone, then through a ClientSession."""
import struct

import numpy as np
import pytest
from PIL import Image

from test_server_commands import TEST_IMAGE, gen_config, run_session  # noqa: F401 (gen_config is a fixture)
from yail.format import METHODS, FormatError, convert, dither, parse_format
from yail.protocol import ADDRESS_BLOCK, ERROR_BLOCK, IMAGE_BLOCK, INFO_BLOCK, PALETTE_BLOCK


def unpack(data, fmt):
    """Packed bytes -> rows of dot values."""
    a = np.frombuffer(data, np.uint8).reshape(fmt.height, -1)
    n = 1 << fmt.bits
    dots = [a >> (8 - fmt.bits * (i + 1)) & n - 1 for i in range(8 // fmt.bits)]
    return np.stack(dots, 2).reshape(fmt.height, fmt.width)


def ramp(w=320, h=200):
    return Image.fromarray(np.tile(np.linspace(0, 255, w).astype(np.uint8), (h, 1)))


# ----- the conversion alone ------------------------------------------------

def test_words():
    f = parse_format("320x200@1xFloydSteinberg")
    assert (f.width, f.height, f.bits, f.method, f.palette) == (320, 200, 1, "FloydSteinberg", False)
    assert parse_format("320x200@4") == parse_format("320X200@4xfloydsteinberg")
    f = parse_format("320x200@8xpalette")
    assert f.palette and f.bits == 8
    f = parse_format("304x168@1xinvertxAtkinson")
    assert (f.method, f.invert) == ("Atkinson", True)
    assert parse_format("80x186@4xwide4").wide == 4


@pytest.mark.parametrize("bad", [
    "", "320x200", "320x200@", "320x200@3", "320x200@256xpalette", "0x200@1", "641x200@8", "320x481@1",
    "321x200@1", "320x200@1xBlah", "320x200@1xBurkesxSierra",
    "320x200@8xpalettexinvert", "320x200@1xskip0", "-8x200@1", "99999x1@1"])
def test_wrong_words(bad):
    with pytest.raises(FormatError):
        parse_format(bad)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_grey_is_kept(method, bits):
    """Each part of a ramp is as bright after the conversion as before."""
    f = parse_format("320x200@%dx%s" % (bits, method))
    data, palette = convert(ramp(), f)
    assert (len(data), palette) == (f.image_bytes, b"")
    if method == "none" and bits < 4:
        return
    got = unpack(data, f) * (255 / ((1 << bits) - 1))
    want = np.asarray(ramp(), float)
    # (Atkinson drops a quarter of the error: more contrast)
    limit = (35 if bits == 1 else 14) if method == "Atkinson" else 5
    for x in range(40, 280, 40):
        assert abs(got[8:192, x:x + 32].mean() - want[:, x:x + 32].mean()) < limit, x


def test_floyd_steinberg_by_hand():
    # 100 -> 0, error 100: right 143.75 -> 1, error -111.25; below 110.4 -> 0; last 119.8 -> 0
    grey = np.array([[100., 100.], [100., 100.]])
    assert dither(grey, 2, "FloydSteinberg").tolist() == [[0, 1], [0, 0]]


def test_invert_and_order():
    im = Image.new("L", (16, 8))
    im.paste(255, (0, 0, 1, 8))                           # the left dot is white
    assert convert(im, parse_format("16x8@1xnone"))[0] == b"\x80\x00" * 8
    assert convert(im, parse_format("16x8@1xnonexinvert"))[0] == b"\x7f\xff" * 8
    assert convert(im, parse_format("16x8@2xnone"))[0] == b"\xc0\0\0\0" * 8
    assert convert(im, parse_format("16x8@4xnone"))[0] == (b"\xf0" + bytes(7)) * 8


def test_fit():
    im = Image.new("RGB", (100, 200), "white")
    f = parse_format("320x200@1")
    a = unpack(convert(im, f)[0], f)
    assert a[:, 111:209].all() and not a[:, :109].any() and not a[:, 211:].any()
    f = parse_format("80x200@4xwide4")                    # dots 4 wide: a quarter as many
    assert len(np.flatnonzero(unpack(convert(im, f)[0], f)[100])) in (24, 25, 26)
    f = parse_format("320x200@1")                         # see-through: white
    assert unpack(convert(Image.new("RGBA", (32, 20)), f)[0], f).all()


@pytest.mark.parametrize("words, low", [("8xpalette", 0), ("4xpalettexnone", 0), ("2xpalette", 0),
                                        ("8xpalettexskip0", 1)])
def test_palette(words, low):
    im = Image.new("RGB", (64, 64), (200, 10, 30))
    im.paste((10, 60, 220), (32, 0, 64, 64))
    f = parse_format("64x64@" + words)
    data, palette = convert(im, f)
    assert len(palette) == 3 << f.bits
    index = unpack(data, f)
    assert int(index.min()) >= low
    rgb = np.frombuffer(palette, np.uint8).reshape(-1, 3)[index].astype(int)
    assert abs(rgb - np.asarray(im, int)).max() < 9
    assert not low or palette[:3] == b"\0\0\0"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_colour_is_kept_with_a_palette(method, bits):
    """Each part of a picture of colour ramps has about the colour it had (the corners lie outside
    what a small palette can mix: hence the wide limits)."""
    x, y = np.meshgrid(np.linspace(0, 255, 160), np.linspace(0, 255, 96))
    rgb = np.stack([x, y, 255 - x], 2).astype(np.uint8)
    f = parse_format("160x96@%dxpalettex%s" % (bits, method))
    data, palette = convert(Image.fromarray(rgb), f)
    assert (len(data), len(palette)) == (f.image_bytes, 3 << bits)
    index = unpack(data, f)
    got = np.frombuffer(palette, np.uint8).reshape(-1, 3)[index].astype(float)
    if method == "none" and bits < 8:
        return
    limit = {2: 70, 4: 40, 8: 12}[bits] * (2 if method in ("Atkinson", "none", "Bayer4", "Bayer8") else 1)
    for top in range(0, 96, 32):
        for left in range(0, 160, 32):
            part = (slice(top, top + 32), slice(left, left + 32))
            assert abs(got[part].mean((0, 1)) - rgb[part].mean((0, 1))).max() < limit, (top, left)


# ----- through a session -----------------------------------------------------

def packets(data):
    """What a session sent -> a list of (version, {block type: data}); nothing may be left over."""
    out = []
    while data:
        version, count, data = tuple(data[:3]), data[4], data[5:]
        blocks = {}
        for _ in range(count):
            kind, size = struct.unpack("<BI", data[:5])
            blocks[kind], data = data[5:5 + size], data[5 + size:]
            assert len(blocks[kind]) == size
        out.append((version, blocks))
    return out


@pytest.fixture()
def files(tmp_path):
    """Five pictures and one that is none."""
    for i in range(5):
        noise = np.random.default_rng(i).integers(0, 255, (60 + 20 * i, 90, 3), np.uint8)
        Image.fromarray(noise).save(tmp_path / ("%d.png" % i))
    (tmp_path / "broken.jpg").write_bytes(b"not a picture")
    return sorted(str(p) for p in tmp_path.iterdir())


def test_files_each_once_then_by_number(gen_config, files):
    got = packets(run_session(b"format 304x168@1xinvert\nfiles\n" + b"next\n" * 9, gen_config, files))
    assert len(got) == 10
    seen = {}
    for i, (version, blocks) in enumerate(got):
        number, count, w, h, bits, has_palette = struct.unpack("<HHHHBB", blocks[INFO_BLOCK])
        assert (version, count, w, h, bits, has_palette) == ((1, 5, 0), 6, 304, 168, 1, 0)
        assert len(blocks[IMAGE_BLOCK]) == 304 // 8 * 168
        assert seen.setdefault(number, blocks[IMAGE_BLOCK]) == blocks[IMAGE_BLOCK]
        if i == 4:
            assert len(seen) == 5                         # each once before any comes again
    broken = files.index([f for f in files if f.endswith("broken.jpg")][0]) + 1
    assert broken not in seen

    asks = b"".join(b"picture %d\n" % n for n in seen)    # again by number: the same bytes
    got = packets(run_session(b"format 304x168@1xinvert\nfiles\n" + asks, gen_config, files))
    assert [b[IMAGE_BLOCK] for _, b in got[1:]] == list(seen.values())


def test_picture_in_another_format_and_errors(gen_config, files):
    got = packets(run_session(
        b"format 304x168@1 files\nformat 184x320@1\npicture 2\npicture 0\npicture 99\npicture x\npicture\n"
        b"format 5x5@9\npicture 2\nformat 320x200@8xpalette picture 2 quit", gen_config, files))
    kinds = [sorted(b) for _, b in got]
    turned = sorted([INFO_BLOCK, IMAGE_BLOCK])
    assert kinds == [turned, turned] + [[ERROR_BLOCK]] * 5 + [turned, sorted([PALETTE_BLOCK, IMAGE_BLOCK, INFO_BLOCK])]
    assert struct.unpack("<HHHH", got[1][1][INFO_BLOCK][:8]) == (2, 6, 184, 320)
    assert len(got[1][1][IMAGE_BLOCK]) == 23 * 320
    assert b"format" in got[6][1][ERROR_BLOCK]            # a wrong format: said so, and the one before stays
    assert len(got[7][1][IMAGE_BLOCK]) == 23 * 320
    assert (len(got[8][1][PALETTE_BLOCK]), len(got[8][1][IMAGE_BLOCK])) == (768, 64000)


def test_picture_too_early(gen_config, files):
    for asks in (b"picture 1 quit", b"files picture 1 quit", b"format 320x200@1 picture 1 quit"):
        got = packets(run_session(b"gfx 16 " + asks, gen_config, files))
        assert sorted(got[-1][1]) == [ERROR_BLOCK], asks


def test_search_showurl_gen_use_the_format(gen_config, files, monkeypatch):
    monkeypatch.setattr("yail.server.search_images", lambda term, max_images=1000: files[:2])
    got = packets(run_session(b'format 320x200@4xAtkinson search "two words" next quit', gen_config))
    assert [struct.unpack("<HH", b[INFO_BLOCK][:4])[1] for _, b in got] == [2, 2]
    assert {struct.unpack("<H", b[INFO_BLOCK][:2])[0] for _, b in got} == {1, 2}
    assert all(len(b[IMAGE_BLOCK]) == 160 * 200 for _, b in got)

    monkeypatch.setattr("yail.server.generate_image", lambda prompt, cfg, model=None: TEST_IMAGE)
    got = packets(run_session(b'format 160x192@2xwide2 gen some-model "a red rocket" next quit', gen_config))
    assert [(v, struct.unpack("<HHHHBB", b[INFO_BLOCK]), len(b[IMAGE_BLOCK])) for v, b in got] == \
        [((1, 5, 0), (1, 1, 160, 192, 2, 0), 40 * 192)] * 2   # each by itself: 1 of 1

    monkeypatch.setattr("yail.server.fetch_image", lambda url=None, filepath=None: Image.open(TEST_IMAGE))
    got = packets(run_session(b"format 320x200@1 showurl http://example.invalid/a.png", gen_config))
    assert [len(b[IMAGE_BLOCK]) for _, b in got] == [8000]


def test_video_uses_the_format(gen_config, monkeypatch):
    monkeypatch.setattr("yail.server.camera_available", lambda: True)
    monkeypatch.setattr("yail.server.capture_camera_image", lambda: Image.open(TEST_IMAGE))
    got = packets(run_session(b"format 320x200@1 video next quit", gen_config))
    assert [len(b[IMAGE_BLOCK]) for _, b in got] == [8000, 8000]


def test_gfx_after_format_is_the_old_form_again(gen_config):
    old = run_session(b"gfx 4 files quit", gen_config, [TEST_IMAGE])
    assert run_session(b"format 320x200@1 gfx 4 files quit", gen_config, [TEST_IMAGE]) == old
    assert run_session(b"gfx 4\nfiles\nquit\n", gen_config, [TEST_IMAGE]) == old


def test_query(gen_config):
    def lines(asks):
        text = run_session(asks, gen_config).decode()
        assert text.endswith("\r\n")
        return text.split("\r\n")[:-2]

    assert lines(b"query")[0] == "YAIL 1.5"
    assert [line.split(";")[0] for line in lines(b"query methods")] == METHODS
    assert {"search", "format", "picture", "showurl"} <= set(lines(b"query commands"))
    assert lines(b"query nonsense") == []
    assert run_session(b"query\nquery nonsense\n", gen_config).endswith(b"\r\n\r\n\r\n")


def test_query_leaves_the_next_command(gen_config):
    assert run_session(b"query nonsense bogus-command", gen_config) == b"\r\nOK: ACK!\r\n"
    got = run_session(b"query next", gen_config)           # a bare query, then "next"
    assert got.startswith(b"YAIL 1.5\r\n") and got.endswith(b"\r\n\r\n" + run_session(b"next", gen_config))
    assert b"width;" in run_session(b"query format quit", gen_config)   # always the query


def test_query_commands_says_what_is_set_up(gen_config, files, monkeypatch):
    def commands(filenames):
        return run_session(b"query commands", gen_config, filenames).decode().split("\r\n")[:-2]

    monkeypatch.setattr("yail.server.OPENAI_AVAILABLE", False)
    monkeypatch.setattr("yail.server.GEMINI_AVAILABLE", False)
    monkeypatch.setattr("yail.server.PYGAME_AVAILABLE", False)
    assert not {"files", "gen", "gen-gemini", "video", "openai-config"} & set(commands([]))
    monkeypatch.setattr("yail.server.OPENAI_AVAILABLE", True)
    monkeypatch.setattr("yail.server.PYGAME_AVAILABLE", True)
    got = set(commands(files))
    assert {"files", "gen", "video", "search", "showurl"} <= got and "gen-gemini" not in got


def test_a_single_picture_again_in_another_format(gen_config, monkeypatch):
    """gen, showurl, video: "picture 1" sends the same picture again; nothing is made or fetched anew."""
    made = []
    monkeypatch.setattr("yail.server.generate_image", lambda prompt, cfg, model=None: made.append(1) or TEST_IMAGE)
    got = packets(run_session(b'format 304x168@1 gen some-model "a red rocket"\nformat 168x304@1\npicture 1\n'
                              b"picture 2\n", gen_config))
    assert len(made) == 1
    assert [sorted(b) for _, b in got] == [[IMAGE_BLOCK, INFO_BLOCK]] * 2 + [[ERROR_BLOCK]]
    assert struct.unpack("<HHHH", got[1][1][INFO_BLOCK][:8]) == (1, 1, 168, 304)


def test_format_after_a_search_starts_a_numbered_set(gen_config, files):
    got = packets(run_session(b"gfx 16 files\nformat 320x200@1\nnext\nnext\npicture 3\n", gen_config, files[:5]))
    assert [struct.unpack("<HH", b[INFO_BLOCK][:4])[1] for _, b in got[1:]] == [5, 5, 5]
    assert struct.unpack("<H", got[3][1][INFO_BLOCK][:2])[0] == 3


def test_more_pictures_than_two_bytes_count(gen_config, files):
    many = (files[:5] * 14000)                             # 70000 names
    got = packets(run_session(b"format 320x200@1 files next quit", gen_config, many))
    assert [struct.unpack("<HH", b[INFO_BLOCK][:4])[1] for _, b in got] == [0xFFFF] * 2


def split_session(pieces, gen_config, filenames=None):
    """As run_session, but the request goes out in pieces, each in a send of its own."""
    import socket, threading, time
    from yail.config import ServerConfig
    from yail.server import ClientSession
    server_sock, client_sock = socket.socketpair()
    session = ClientSession(server_sock, 1, ServerConfig(), gen_config, filenames or [])

    def run():
        try:
            session.run()
        except Exception:
            pass
        finally:
            server_sock.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    for piece in pieces:
        client_sock.sendall(piece)
        time.sleep(0.15)
    client_sock.shutdown(socket.SHUT_WR)
    received = b""
    client_sock.settimeout(10)
    while chunk := client_sock.recv(65536):
        received += chunk
    client_sock.close()
    thread.join(timeout=2)
    return received


def test_a_command_in_two_pieces(gen_config, files):
    whole = run_session(b"format 16x8@1xnone\nfiles\npicture 1\nquit\n", gen_config, files[:1])
    assert len(packets(whole)) == 2
    for pieces in ([b"format 16x8@1xnone\nfil", b"es\npicture 1\nquit\n"],
                   [b"format 16x8@1xnone\nfiles\npict", b"ure", b" 1\nquit\n"],
                   [b"format 16x8@1xnone\r", b"\nfiles\r\npicture 1\r\n", b"quit\r\n"],
                   [b"format 16x8@1xnone\nfiles\npicture 1"]):              # the end comes with the close
        assert split_session(pieces, gen_config, files[:1]) == whole, pieces
    # the old client: no line ends, every send is taken as it comes
    assert split_session([b"gfx 4", b"files"], gen_config, files[:1]) == run_session(b"gfx 4 files", gen_config, files[:1])


def test_a_photo_taken_sideways_is_upright(gen_config, tmp_path):
    """A JPEG that says "turn me" (EXIF orientation 6) is turned, for format; gfx stays as it was."""
    stored = Image.new("L", (64, 32), 0)                  # stored lying: its left side is the top of the true picture
    stored.paste(255, (0, 0, 32, 32))
    exif = Image.Exif()
    exif[0x0112] = 6
    name = str(tmp_path / "sideways.jpg")
    stored.save(name, exif=exif, quality=95)
    f = parse_format("32x64@1xnone")
    upright = unpack(convert(Image.open(name), f)[0], f)
    assert upright[:28].all() and not upright[36:].any()  # white above, black below
    plain = str(tmp_path / "plain.jpg")
    stored.save(plain, quality=95)
    assert run_session(b"gfx 4 files quit", gen_config, [name]) == run_session(b"gfx 4 files quit", gen_config, [plain])


def test_the_address_of_a_picture_from_the_web(gen_config, files, monkeypatch):
    """search and showurl tell where the picture came from, before the picture; files, gen and video do not."""
    long = "http://test.invalid/" + "a" * 240                                  # 260 bytes: too long
    odd = "http://test.invalid/caf\u00e9.png"                                   # not plain ASCII
    found = ["http://test.invalid/one.png?x=1&y=2", long, odd]
    where = dict(zip(found, files))
    monkeypatch.setattr("yail.server.search_images", lambda term, max_images=1000: found)
    monkeypatch.setattr("yail.server.fetch_image",
                        lambda url=None, filepath=None: Image.open(where.get(url, filepath or TEST_IMAGE)))
    monkeypatch.setattr("yail.server.generate_image", lambda prompt, cfg, model=None: "http://test.invalid/generated.png")

    def told(asks, filenames=None):
        out = []
        for _, blocks in packets(run_session(asks, gen_config, filenames)):
            kinds = list(blocks)
            if INFO_BLOCK not in blocks:                  # (a "gfx" picture)
                continue
            if ADDRESS_BLOCK in blocks:
                assert kinds.index(ADDRESS_BLOCK) == kinds.index(IMAGE_BLOCK) - 1 and kinds[0] == INFO_BLOCK
            out.append((struct.unpack("<H", blocks[INFO_BLOCK][:2])[0], blocks.get(ADDRESS_BLOCK)))
        return out

    one = found[0].encode()
    got = told(b'format 320x200@8xpalette search "x"\nnext\nnext\npicture 1\n')
    assert sorted(got[:3], key=lambda g: g[0]) == [(1, one), (2, None), (3, None)] and got[3] == (1, one)
    got = told(b"gfx 16 search x\nformat 320x200@1\nnext\npicture 1\n")               # a set begun after the search
    assert got[-1] == (1, one)
    assert told(b"format 320x200@1 showurl " + one + b"\nformat 200x320@1\npicture 1\n") == [(1, one)] * 2
    assert told(b"format 320x200@1 showurl " + long.encode()) == [(1, None)]
    assert all(a is None for _, a in told(b"format 320x200@1 files\nnext\npicture 1\n", files[:2]))
    assert told(b'format 320x200@1 gen some-model "a rocket"\npicture 1\n') == [(1, None)] * 2
    monkeypatch.setattr("yail.server.camera_available", lambda: True)
    monkeypatch.setattr("yail.server.capture_camera_image", lambda: Image.open(TEST_IMAGE))
    assert told(b"format 320x200@1 video\npicture 1\n") == [(1, None)] * 2
