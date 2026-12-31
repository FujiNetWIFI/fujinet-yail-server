"""Threaded TCP server speaking the YAIL client protocol.

One thread per client; all per-connection state lives in ClientSession.
The byte-level responses are frozen for compatibility with deployed
client binaries (see PROTOCOL.md).
"""
import logging
import random
import re
import socket
import threading
import time
from io import BytesIO

import requests
from PIL import Image

from yail.camera import PYGAME_AVAILABLE, camera_available, capture_camera_image, init_camera
from yail.config import ImageGenConfig, ServerConfig
from yail.gen import GEMINI_AVAILABLE, OPENAI_AVAILABLE, generate_image
from yail.format import Format, FormatError, packet, parse_format, query
from yail.imaging import convert_image_to_yail
from yail.modes import MACHINES
from yail.protocol import GRAPHICS_8, build_error_packet
from yail.search import search_images

logger = logging.getLogger(__name__)

SOCKET_WAIT_TIME = 1      # seconds between retries on a bad image
MAX_STREAM_RETRIES = 10   # attempts before giving up on a source list
CLIENT_TIMEOUT = 300      # seconds
DOWNLOAD_TIMEOUT = 5      # seconds
IMAGE_URL_EXTS = [".jpg", ".jpeg", ".gif", ".png"]
COMMANDS = ["search", "files", "showurl", "next", "picture", "format", "gfx", "query",
            "gen", "gen-gemini", "video", "openai-config", "quit"]
MAX_PICTURES = 0xFFFF     # a set's numbers are sent in 2 bytes
HTTP_METHODS = (b"GET", b"POST", b"PUT", b"DELETE", b"HEAD")
HTTP_FORBIDDEN = (b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\n"
                  b"Content-Length: 11\r\n\r\nNot Allowed")


def strip_quotes(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1]
    return text


def take_phrase(tokens: list[str]) -> tuple[str, list[str]]:
    """Take a prompt/phrase from the front of a token list.

    A leading double quote groups tokens until the closing quote; without
    quotes all remaining tokens are consumed (legacy behavior, where the
    phrase always ends the request buffer).
    """
    if tokens and tokens[0].startswith('"'):
        for i, token in enumerate(tokens):
            if token.endswith('"') and (i > 0 or len(token) > 1):
                return strip_quotes(" ".join(tokens[:i + 1])), tokens[i + 1:]
    return strip_quotes(" ".join(tokens)), []


def fetch_image(url: str | None = None, filepath: str | None = None) -> Image.Image:
    """Load a PIL image from a URL or a local path."""
    if url is not None:
        logger.info(f"Loading {url}")
        response = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT)
        image_data = b""
        for chunk in response.iter_content(4096):
            image_data += chunk
        return Image.open(BytesIO(image_data))
    return Image.open(filepath)


class Pictures:
    """The numbered pictures of a search or of the files, for a client that has asked for a format."""

    def __init__(self, sources: list[str], only: Image.Image | None = None, web: bool = False,
                 address: str | None = None):
        self.sources = list(sources)[:MAX_PICTURES]
        self.bad: set[int] = set()
        self.order: list[int] = []
        self.last: tuple[int, Image.Image] | None = None  # asked for again, it is not fetched again
        self.single = only is not None                    # one picture that is not from a search or the files
        self.web = web                                    # found by a search: their addresses may be told
        self.only_address = address                       # of a single picture asked for with "showurl"
        if self.single:
            self.sources, self.last = ["(the last picture)"], (1, only)

    def address(self, number: int) -> str | None:
        """The web address a client may fetch picture `number` from again (never a file's name)."""
        if self.single:
            return self.only_address
        return self.sources[number - 1] if self.web else None

    def next_number(self) -> int:
        """Each picture once, in any order, then again in another; 0: none left."""
        good = [n for n in range(1, len(self.sources) + 1) if n not in self.bad]
        self.order = [n for n in self.order if n not in self.bad]
        if not self.order and good:
            self.order = random.sample(good, len(good))
            if len(good) > 1 and self.last and self.order[-1] == self.last[0]:
                self.order.reverse()  # (not the same one twice in a row)
        return self.order.pop() if self.order else 0

    def picture(self, number: int) -> Image.Image:
        if not self.last or self.last[0] != number:
            source = self.sources[number - 1]
            is_url = source.startswith(("http://", "https://"))
            image = fetch_image(url=source) if is_url else fetch_image(filepath=source)
            image.load()
            self.last = (number, image)
        return self.last[1]


class ClientSession:
    """State and command handling for a single client connection."""

    def __init__(self, client_socket: socket.socket, thread_id: int,
                 server_config: ServerConfig, gen_config: ImageGenConfig,
                 filenames: list[str]):
        self.socket = client_socket
        self.thread_id = thread_id
        self.server_config = server_config
        self.gen_config = gen_config
        self.filenames = filenames

        self.gfx_mode: int | Format = GRAPHICS_8  # a Format once the client has sent "format"
        self.pictures: Pictures | None = None     # numbered, for search and files after "format"
        self.client_mode: str | None = None
        self.last_prompt: str | None = None
        self.last_model: str | None = None
        self.urls: list[str] = []
        self.done = False

    # ----- low-level send helpers -------------------------------------

    def send_text(self, message: str, is_error: bool = False) -> None:
        """Send a text (OK:) or binary error-packet response to the client."""
        try:
            if is_error:
                mode = 0 if isinstance(self.gfx_mode, Format) else self.gfx_mode
                self.socket.sendall(build_error_packet(message.encode("utf-8"), mode))
                logger.warning(f"{self.thread_id} Sent error to client: {message}")
            else:
                self.socket.sendall(f"OK: {message}\r\n".encode("utf-8"))
                logger.info(f"{self.thread_id} Sent response to client: {message}")
        except Exception as e:
            logger.error(f"{self.thread_id} Failed to send response to client: {e}")

    def encode(self, image: Image.Image, number: int = 0, count: int = 0, address: str | None = None) -> bytes:
        """The picture as the client wants it: a v1.5 packet after "format", else as "gfx" says."""
        if isinstance(self.gfx_mode, Format):
            return packet(image, self.gfx_mode, number, count, address)
        return convert_image_to_yail(image, self.gfx_mode)

    def send_single(self, image: Image.Image, address: str | None = None) -> None:
        """A picture by itself (showurl, gen, video). After "format" it is picture 1 of 1, so that
        "picture 1" can send it again in another format without fetching or generating it anew."""
        if isinstance(self.gfx_mode, Format):
            image.load()
            self.pictures = Pictures([], only=image, address=address)
            self.socket.sendall(self.encode(image, 1, 1, address))
        else:
            self.socket.sendall(self.encode(image))

    def available_commands(self) -> list[str]:
        """What this server is set up for: the answer to "query commands"."""
        off = set()
        if not self.filenames:
            off.add("files")
        if not GEMINI_AVAILABLE:
            off.add("gen-gemini")
        if not (GEMINI_AVAILABLE or OPENAI_AVAILABLE):
            off |= {"gen", "openai-config"}
        if not PYGAME_AVAILABLE:
            off.add("video")
        return [c for c in COMMANDS if c not in off]

    def stream_numbered(self, number: int = 0) -> None:
        """Send picture `number` of the set, or (0) the next one that can be loaded."""
        pictures, wanted = self.pictures, number
        for _ in range(MAX_STREAM_RETRIES):
            number = wanted or pictures.next_number()
            if not number:
                break
            try:
                data = self.encode(pictures.picture(number), number, len(pictures.sources), pictures.address(number))
            except Exception as e:
                logger.warning(f"{self.thread_id} Problem with {pictures.sources[number - 1]}: {e}")
                pictures.bad.add(number)
                if wanted:
                    self.send_text("The picture cannot be loaded", is_error=True)
                    return
                continue
            self.socket.sendall(data)
            return
        self.send_text("No images found", is_error=True)

    def stream_image(self, url: str | None = None, filepath: str | None = None, tell: bool = False) -> bool:
        """Convert one image source to YAI bytes and send it. True on success."""
        try:
            image = fetch_image(url=url, filepath=filepath)
            self.send_single(image, url if tell else None)   # (told only for "showurl": not where a generated picture lies)
            return True
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:
            logger.error(f"{self.thread_id} Failed to stream {url or filepath}: {e}")
            return False

    def stream_random_from_urls(self) -> None:
        if not self.urls:
            self.send_text("No images found", is_error=True)
            return
        for _ in range(MAX_STREAM_RETRIES):
            url = random.choice(self.urls)
            if self.stream_image(url=url):
                return
            logger.warning(f"{self.thread_id} Problem with {url}, trying another...")
            time.sleep(SOCKET_WAIT_TIME)
        self.send_text("Could not load any image", is_error=True)

    def stream_random_from_files(self) -> None:
        if not self.filenames:
            self.send_text("No image files available", is_error=True)
            return
        for _ in range(MAX_STREAM_RETRIES):
            filename = random.choice(self.filenames)
            if self.stream_image(filepath=filename):
                return
            logger.warning(f"{self.thread_id} Problem with {filename}, trying another...")
            time.sleep(SOCKET_WAIT_TIME)
        self.send_text("Could not load any image", is_error=True)

    def stream_generated(self, prompt: str, model: str | None = None) -> None:
        logger.info(f"{self.thread_id} Generating image with prompt: '{prompt}'")
        url_or_path = generate_image(prompt, self.gen_config, model=model)
        if not url_or_path:
            self.send_text("Failed to generate image", is_error=True)
            return
        if url_or_path.startswith("http"):
            ok = self.stream_image(url=url_or_path)
        else:
            ok = self.stream_image(filepath=url_or_path)
        if not ok:
            self.send_text("Failed to stream generated image", is_error=True)

    def stream_camera_frame(self) -> None:
        if not camera_available():
            # Lazy init: the legacy server probed the default camera at
            # startup; here the first 'video' request triggers the probe.
            init_camera(self.server_config.camera)
        if not camera_available():
            self.send_text("No camera available on server", is_error=True)
            return
        frame = capture_camera_image()
        if frame is None:
            self.send_text("Failed to capture camera image", is_error=True)
            return
        self.send_single(frame)

    # ----- command handlers --------------------------------------------

    def handle_video(self, tokens: list[str]) -> list[str]:
        self.client_mode = "video"
        self.stream_camera_frame()
        return tokens[1:]

    def handle_search(self, tokens: list[str]) -> list[str]:
        self.client_mode = "search"
        prompt, rest = take_phrase(tokens[1:])
        logger.info(f"{self.thread_id} Received search '{prompt}'")
        self.urls = search_images(prompt)
        if isinstance(self.gfx_mode, Format):
            self.pictures = Pictures(self.urls, web=True)
            self.stream_numbered()
        else:
            self.pictures = None
            self.stream_random_from_urls()
        return rest

    def handle_generate(self, tokens: list[str]) -> list[str]:
        # Client format: gen <model> "<prompt>"
        self.client_mode = "generate"
        if len(tokens) < 3:
            self.send_text("Usage: gen <model> <prompt>", is_error=True)
            return []
        model = tokens[1]
        prompt, rest = take_phrase(tokens[2:])
        logger.info(f"{self.thread_id} Received {tokens[0]} model={model} prompt='{prompt}'")
        self.last_prompt = prompt
        self.last_model = model
        self.stream_generated(prompt, model=model)
        return rest

    def handle_generate_gemini(self, tokens: list[str]) -> list[str]:
        self.client_mode = "generate"
        prompt, rest = take_phrase(tokens[1:])
        logger.info(f"{self.thread_id} Received gen-gemini prompt='{prompt}'")
        self.last_prompt = prompt
        self.last_model = self.gen_config.DEFAULT_GEMINI_MODEL
        self.stream_generated(prompt, model=self.last_model)
        return rest

    def handle_showurl(self, tokens: list[str]) -> list[str]:
        self.client_mode = "showurl"
        url = strip_quotes(" ".join(tokens[1:]))
        logger.info(f"{self.thread_id} Received showurl {url}")
        if not url.startswith("http"):
            self.send_text("Invalid URL", is_error=True)
        elif not self.stream_image(url=url, tell=True):
            self.send_text("Failed to load URL", is_error=True)
        return []

    def handle_files(self, tokens: list[str]) -> list[str]:
        self.client_mode = "files"
        if isinstance(self.gfx_mode, Format):
            self.pictures = Pictures(self.filenames)
            self.stream_numbered()
        else:
            self.pictures = None
            self.stream_random_from_files()
        return tokens[1:]

    def handle_next(self, tokens: list[str]) -> list[str]:
        if isinstance(self.gfx_mode, Format) and self.client_mode in ("search", "files"):
            if not self.pictures or self.pictures.single:  # (the format came after the search)
                web = self.client_mode == "search"
                self.pictures = Pictures(self.urls if web else self.filenames, web=web)
            self.stream_numbered()
        elif self.client_mode == "search":
            self.stream_random_from_urls()
        elif self.client_mode == "video":
            self.stream_camera_frame()
        elif self.client_mode == "generate":
            logger.info(f"{self.thread_id} Regenerating image with prompt: '{self.last_prompt}'")
            self.stream_generated(self.last_prompt, model=self.last_model)
        elif self.client_mode == "files":
            self.stream_random_from_files()
        else:
            self.send_text("No previous command to repeat", is_error=True)
        return tokens[1:]

    def handle_gfx(self, tokens: list[str]) -> list[str]:
        try:
            self.gfx_mode = int(tokens[1])
            logger.info(f"{self.thread_id} Graphics mode set to {self.gfx_mode}")
        except (IndexError, ValueError):
            self.send_text("Usage: gfx <mode>", is_error=True)
            return []
        return tokens[2:]

    def handle_format(self, tokens: list[str]) -> list[str]:
        """format WxH@BITS[xWORD...]: no answer if it is right; if not, an error, and the one before stays."""
        try:
            self.gfx_mode = parse_format(tokens[1] if len(tokens) > 1 else "")
            logger.info(f"{self.thread_id} Format set to {self.gfx_mode}")
        except FormatError as e:
            self.send_text(str(e), is_error=True)
        return tokens[2:]

    def handle_picture(self, tokens: list[str]) -> list[str]:
        """picture K: picture K of the set once more, in the format now set."""
        text = tokens[1] if len(tokens) > 1 else ""
        if (not isinstance(self.gfx_mode, Format) or not self.pictures or not text.isdigit()
                or not 1 <= int(text) <= len(self.pictures.sources)):
            self.send_text("There is no such picture", is_error=True)
        else:
            self.stream_numbered(int(text))
        return tokens[2:]

    def handle_query(self, tokens: list[str]) -> list[str]:
        """query [WORD]: text lines, then an empty line. The next word is the query's own,
        unless it is a command ("query quit"); "query format" is always the query."""
        words = tokens[1:2]
        if words and words[0] in COMMANDS and words[0] != "format":
            words = []
        if words == ["modes"] and len(tokens) > 2 and tokens[2].lower() in MACHINES:
            words = tokens[1:3]                           # query modes atari
        self.socket.sendall(query(words, self.available_commands()))
        return tokens[1 + len(words):]

    def handle_openai_config(self, tokens: list[str]) -> list[str]:
        tokens = tokens[1:]
        if not tokens:
            self.send_text(f"Current OpenAI config: {self.gen_config}")
            return []

        param = tokens[0].lower()
        tokens = tokens[1:]
        if not tokens:
            self.send_text(f"Current OpenAI config: {self.gen_config}")
            return []

        value = tokens[0]
        tokens = tokens[1:]

        if param == "model":
            if self.gen_config.set_model(value):
                self.send_text(f"OpenAI model set to {value}")
            else:
                self.send_text("Invalid model. Use a gpt-image or gemini model name", is_error=True)
        elif param == "size":
            if self.gen_config.set_size(value):
                self.send_text(f"Image size set to {value}")
            else:
                self.send_text("Invalid size for the configured model", is_error=True)
        elif param == "quality":
            if self.gen_config.set_quality(value):
                self.send_text(f"Image quality set to {value}")
            else:
                self.send_text("Invalid quality for the configured model", is_error=True)
        elif param == "style":
            if self.gen_config.set_style(value):
                self.send_text(f"Image style set to {value}")
            else:
                self.send_text("Invalid style. Use 'vivid' or 'natural'", is_error=True)
        elif param == "system_prompt":
            self.gen_config.set_system_prompt(value)
            self.send_text(f"System prompt set to {value}")
        else:
            self.send_text(f"Unknown parameter '{param}'. Use 'model', 'size', 'quality', "
                           f"'style', or 'system_prompt'", is_error=True)
        return tokens

    def handle_quit(self, tokens: list[str]) -> list[str]:
        self.done = True
        return tokens[1:]

    # ----- main loop ----------------------------------------------------

    def run(self) -> None:
        self.socket.settimeout(CLIENT_TIMEOUT)
        tokens: list[str] = []
        lines: list[str] = []  # whole lines that came together with the one before
        held = b""             # the start of a line whose end has not come yet

        while not self.done:
            if not tokens and lines:
                tokens = lines.pop(0).split(" ")
            elif not tokens:
                request = self.socket.recv(1024)
                if not request and not held:
                    break
                logger.info(f"{self.thread_id} Client request {request!r}")

                if request.startswith(HTTP_METHODS):
                    logger.warning(f"{self.thread_id} HTTP request detected - sending 403")
                    self.socket.sendall(HTTP_FORBIDDEN)
                    break

                # A client that ends its commands with a line end may have one cut in two on the way:
                # what follows the last line end waits for its own. (The old client sends no line
                # ends at all: its requests are taken as they come.)
                closed = not request
                waiting = bool(held)
                request, held = held + request, b""
                if not closed and (waiting or b"\n" in request) and len(request) < 4096 \
                        and not request.endswith((b"\n", b"\r")):
                    cut = request.rfind(b"\n") + 1
                    request, held = request[:cut], request[cut:]
                    if not request:
                        continue

                try:
                    r_string = request.decode("utf-8")
                except UnicodeDecodeError:
                    logger.warning(f"{self.thread_id} Undecodable request, ignoring")
                    continue
                # (a line end left over from the request before is no command of its own)
                first, *lines = re.split("[\r\n]+", r_string.rstrip(" \r\n").lstrip("\r\n"))
                lines = [line.strip(" ") for line in lines if line.strip(" ")]
                tokens = first.split(" ")

            logger.debug(f"{self.thread_id} Tokens {tokens}")
            command = tokens[0]

            if command == "format":
                tokens = self.handle_format(tokens)
            elif command == "picture":
                tokens = self.handle_picture(tokens)
            elif command == "query":
                tokens = self.handle_query(tokens)
            elif command == "video":
                tokens = self.handle_video(tokens)
            elif command == "search":
                tokens = self.handle_search(tokens)
            elif command == "gen-gemini":
                tokens = self.handle_generate_gemini(tokens)
            elif command.startswith("gen"):  # gen, generate
                tokens = self.handle_generate(tokens)
            elif command == "showurl":
                tokens = self.handle_showurl(tokens)
            elif command == "files":
                tokens = self.handle_files(tokens)
            elif command == "next":
                tokens = self.handle_next(tokens)
            elif command == "gfx":
                tokens = self.handle_gfx(tokens)
            elif command == "openai-config":
                tokens = self.handle_openai_config(tokens)
            elif command == "quit":
                tokens = self.handle_quit(tokens)
            else:
                tokens = []
                logger.info(f"{self.thread_id} Unrecognized command: {command!r}")
                self.send_text("ACK!")


class YailServer:
    """Accept loop dispatching one ClientSession per connection."""

    def __init__(self, server_config: ServerConfig, gen_config: ImageGenConfig,
                 filenames: list[str]):
        self.server_config = server_config
        self.gen_config = gen_config
        self.filenames = filenames
        self.server_socket: socket.socket | None = None
        self.active_threads: list[threading.Thread] = []
        self._connections = 0
        self._lock = threading.Lock()
        self._next_id = 0

    def _handle_client(self, client_socket: socket.socket, thread_id: int) -> None:
        with self._lock:
            self._connections += 1
            logger.info(f"Starting connection {thread_id} "
                        f"(active: {self._connections})")

        session = ClientSession(client_socket, thread_id, self.server_config,
                                self.gen_config, self.filenames)
        try:
            session.run()
        except socket.timeout:
            logger.warning(f"Client connection {thread_id} timed out")
        except ConnectionResetError:
            logger.warning(f"Client connection {thread_id} was reset by the client")
        except BrokenPipeError:
            logger.warning(f"Client connection {thread_id} has a broken pipe")
        except OSError as e:
            logger.warning(f"Client connection {thread_id} socket error: {e}")
        except Exception as e:
            logger.error(f"Error handling client connection {thread_id}: {e}", exc_info=True)
        finally:
            try:
                client_socket.close()
            except OSError:
                pass
            with self._lock:
                self._connections -= 1
                logger.info(f"Closed connection {thread_id} (active: {self._connections})")

    def bind(self) -> None:
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.server_config.host, self.server_config.port))
        self.server_socket.listen(10)

    def serve_forever(self) -> None:
        if self.server_socket is None:
            self.bind()

        logger.info("=" * 50)
        logger.info("YAIL Server started successfully")
        logger.info(f"Listening on {self.server_config.host}:{self.server_config.port}")
        logger.info("=" * 50)

        while True:
            try:
                client_sock, address = self.server_socket.accept()
            except OSError:
                # Socket closed during shutdown.
                break

            logger.info(f"Accepted connection from {address[0]}:{address[1]}")
            self.active_threads = [t for t in self.active_threads if t.is_alive()]
            self._next_id += 1
            thread = threading.Thread(
                target=self._handle_client,
                args=(client_sock, self._next_id),
                daemon=True,
            )
            thread.start()
            self.active_threads.append(thread)

    def shutdown(self) -> None:
        if self.server_socket is not None:
            try:
                self.server_socket.close()
                logger.info("Server socket closed")
            except OSError as e:
                logger.error(f"Error closing server socket: {e}")
        for thread in self.active_threads:
            if thread.is_alive():
                thread.join(timeout=1.0)
