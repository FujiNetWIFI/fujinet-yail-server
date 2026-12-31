"""What the server answers to the requests of the original Atari client (fujinet-yail-client,
src/atari/netimage.c). That client writes "gfx N " (6 bytes), then its request (files, video,
search "words", gen MODEL "prompt", showurl  URL), later "next" for each further picture and
"quit" at the end. It sends no line ends.

answers() gives one line a case: its name, the number of bytes answered and their SHA-256.
tests/golden/old_client/answers.txt holds those lines from the server as it was before
"format" came (commit c2e5aed); tests/test_old_client.py checks that they are still the same.
To make that file again from another tree:

    PYTHONPATH=/that/tree/src python tests/old_client_cases.py > tests/golden/old_client/answers.txt
"""
import hashlib
import random
import socket
import threading
import time
from pathlib import Path

from PIL import Image

PICTURES = Path(__file__).resolve().parent / "golden" / "old_client"

REQUESTS = {
    "files": [b"files", b"next", b"next"],
    "search": [b'search "funny cats"', b"next", b"next"],
    "search-one-word": [b'search "dogs"', b"next"],
    "generate": [b'gen gpt-image-2 "a red rocket on the moon"', b"next"],
    "showurl": [b"showurl  http://test.invalid/2"],                  # (the client sends two spaces)
    "showurl-fails": [b"showurl  http://test.invalid/missing"],
    "video": [b"video", b"next", b"next"],
    "next-first": [b"next"],
    "unknown": [b"hello"],
    "config": [b"openai-config", b"openai-config size 1024x1024", b"openai-config model nonsense"],
}


def answers(patch):
    """patch(name, value) sets yail.server.name for the time of the run: no search, no paid
    picture and no camera is used, only the pictures stored beside this file."""
    import yail.server as server
    from yail.config import ImageGenConfig, ServerConfig

    pics = sorted(str(p) for p in PICTURES.glob("*.png"))
    real_fetch = server.fetch_image

    def fetch(url=None, filepath=None):
        if url is None:
            return real_fetch(filepath=filepath)
        if "missing" in url:
            raise OSError("no such picture")
        return Image.open(pics[0 if "generated" in url else int(url.rsplit("/", 1)[1]) % len(pics)])

    patch("search_images", lambda term, max_images=1000: ["http://test.invalid/%d" % i for i in range(len(pics))])
    patch("fetch_image", fetch)
    patch("generate_image", lambda prompt, cfg, model=None: "http://test.invalid/generated")
    patch("camera_available", lambda: True)
    patch("capture_camera_image", lambda: Image.open(pics[1]))
    patch("SOCKET_WAIT_TIME", 0)

    def session(writes):
        random.seed(6502)                                  # (the server picks pictures at random)
        ours, theirs = socket.socketpair()
        client = server.ClientSession(ours, 1, ServerConfig(), ImageGenConfig(), pics)

        def run():
            try:
                client.run()
            except Exception:
                pass
            finally:
                ours.close()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        got = b""
        for write in writes:                               # each write by itself, the answer read before the next
            theirs.sendall(write)
            theirs.settimeout(0.2)
            try:
                while chunk := theirs.recv(1 << 20):
                    got += chunk
            except socket.timeout:
                pass
        theirs.shutdown(socket.SHUT_WR)
        theirs.settimeout(20)
        while chunk := theirs.recv(1 << 20):
            got += chunk
        theirs.close()
        thread.join(5)
        return got

    lines = []

    def case(name, writes):
        got = session(writes)
        lines.append("%-34s %7d %s" % (name, len(got), hashlib.sha256(got).hexdigest()))

    for mode in (2, 4, 6, 8, 10, 16):
        gfx = ("gfx %d " % mode).encode()[:6]
        for name, asks in REQUESTS.items():
            case("gfx%d %s" % (mode, name), [gfx] + asks + [b"quit"])
            # the first two writes may arrive as one ("gfx 2 files")
            case("gfx%d %s, joined" % (mode, name), [gfx + (b"" if gfx.endswith(b" ") else b" ") + asks[0]] + asks[1:] + [b"quit"])
    case("no gfx: files", [b"files", b"next", b"quit"])
    case("a browser", [b"GET / HTTP/1.1\r\n\r\n"])
    case("gone without quit", [b"gfx 2 ", b"files"])
    return lines


if __name__ == "__main__":
    import yail.server
    print("\n".join(answers(lambda name, value: setattr(yail.server, name, value))))
