# YAIL Wire Protocol

This documents the protocol spoken between the YAIL client (cc65/Atari,
via FujiNet `N:TCP://host:5556/`) and this server, as implemented by the
pre-2.0 server and preserved byte-for-byte by 2.0. Versioning quirks are
historical; do not "fix" them without coordinating a client release.

## Transport

Plain TCP, default port 5556. The client sends whitespace-separated text
commands; the server replies with binary YAI packets (images, errors) or,
for a few configuration commands, plain text lines.

Multiple commands may arrive in one TCP segment (e.g. `gfx 2 files`); the
server consumes them left to right.

Anything that looks like an HTTP request (`GET`, `POST`, `PUT`, `DELETE`,
`HEAD`) receives a fixed `HTTP/1.1 403 Forbidden` response with the body
`Not Allowed`, and the connection is closed.

## Client commands

| Command | Effect |
| --- | --- |
| `gfx <mode>` | Select graphics mode for subsequent images (see mode values). |
| `search "<terms>"` | Image search (DDGS); a random result is converted and streamed. |
| `gen <model> "<prompt>"` | Generate an image with the named model and stream it. |
| `gen-gemini "<prompt>"` | Generate with the default Gemini image model. |
| `showurl <url>` | Fetch a specific image URL and stream it. |
| `files` | Stream a random image from the server's `--paths` collection. |
| `video` | Stream one webcam frame (camera optional on the server). |
| `next` | Repeat the last mode: another search result / regeneration / file / frame. |
| `openai-config [param] [value]` | Get or set generation config (`model`, `size`, `quality`, `style`, `system_prompt`). Replies in text. |
| `format`, `picture`, `query` | Pictures in a form the client asks for: see the section of that name. |
| `quit` | End the session. |

Prompts/terms may be wrapped in double quotes; the quotes are not part of
the value. Unrecognized commands receive the text reply `OK: ACK!\r\n`.

## Graphics mode values

Sent by the client in `gfx <mode>` (decimal) and echoed in packet headers:

| Value | Mode | Native format |
| --- | --- | --- |
| 2 | Graphics 8 | ANTIC mode F: 320×220 here (custom display list), 1-bit pixels, 40 bytes/line, dithered |
| 4 | Graphics 9 | GTIA 16-luminance mode (PRIOR[7:6]=%01): 80×220, two 4-bit pixels per byte, 40 bytes/line |
| 6 | Graphics 15 | ANTIC mode E: 160×220, four 2-bit pixels per byte, 40 bytes/line; 4-level gray ramp via COLBK/PF0/PF1/PF2 |
| 8 | Graphics 11 | GTIA 16-hue mode (PRIOR[7:6]=%11): 80×220, two 4-bit hue indices per byte, 40 bytes/line; luminance from COLBK, pixel value 0 always black |
| 10 | Graphics 10 | GTIA 9-color mode (PRIOR[7:6]=%10): 80×220, two 4-bit pixels per byte; adaptive per-image palette sent in a v1.4 palette block (see below) |
| 16 | VBXE | 320×240, 8-bit palette indices, 256-color RGB palette |

Anything that is not 2, 4, 6, 8, or 10 is treated as VBXE by the server.

> Historical note: the legacy server defined `GRAPHICS_11 = 8` but never
> implemented it; the legacy client sent its internal defines raw
> (`GRAPHICS_10 = 0x08`, `GRAPHICS_11 = 0x10`), so Graphics 10/11
> selections landed in the server's VBXE path and broke. Since v2.x the
> client maps internal modes to wire values explicitly
> (`graphics_mode_to_wire`), and wire value 8 carries Graphics 11 data.
> A legacy client that picks Graphics 10 sends `gfx 8` and now receives
> a well-formed 8807-byte v1.1 packet (hue data shown through the wrong
> GTIA mode) instead of a VBXE packet it cannot parse.

Source: Graphics 8/9 mode facts verified against the Altirra Hardware
Reference Manual (GTIA mode 9, PRIOR[7:6]=%01, p.154) and the Atari
Assembly Language Programmer's Guide via the a8 MCP index.

## YAI image packet, version 1.1 (Graphics 8/9/11/15)

Total 8807 bytes:

| Offset | Size | Value |
| --- | --- | --- |
| 0 | 3 | Version `01 01 00` |
| 3 | 1 | Graphics mode (2, 4, 6, or 8) |
| 4 | 1 | Block token `0x03` |
| 5 | 2 | Payload size, little-endian u16 (`0x2260` = 8800) |
| 7 | 8800 | Framebuffer: 220 lines × 40 bytes |

The client reads the 4-byte header, then 3 more bytes (token + size), then
the framebuffer in chunks of 4080/4080/640 bytes to skip 4KB boundaries.

## YAI image packet, version 1.4 (VBXE)

| Offset | Size | Value |
| --- | --- | --- |
| 0 | 3 | Version `01 04 00` |
| 3 | 1 | Graphics mode (16) |
| 4 | 1 | Number of memory blocks |
| — | — | Per block: 1-byte type, little-endian u32 size, payload |

Block types: `0x04` DL, `0x05` XDL, `0x06` palette, `0x07` image data,
`0xFF` error. The standard VBXE image is two blocks: a 768-byte palette
(256 × RGB) then 76800 bytes of pixel indices. Palette entry 0 is forced
to black; pixel values are shifted up by one accordingly.

## YAI image packet, Graphics 10 (v1.4 framing)

Graphics 10 needs a per-image palette, so it reuses the v1.4 two-block
layout with `gfx_mode = 10`:

| Block | Size | Contents |
| --- | --- | --- |
| `0x06` palette | 9 | Atari color bytes (hue<<4 \| lum) for the GTIA mode 10 sources in register order P0–P3, PF0–PF3, BAK |
| `0x07` image | 8800 | Framebuffer, 220 lines × 40 bytes, two 4-bit pixels per byte |

Pixel values 0–3 select P0–P3, 4–7 select PF0–PF3, 8 selects BAK
(GTIA decodes %10xx as background). The palette is sorted darkest
first because GTIA renders the screen border in P0's color. Total
packet: 8824 bytes.

## Pictures in a form the client asks for (`format`, version 1.5)

A client that is not an Atari with one of the fixed `gfx` modes says what
it wants. Nothing here changes what a client gets that never sends
`format`.

### Commands

| Command | Effect |
| --- | --- |
| `format <W>x<H>@<BITS>[x<WORD>...]` | The form of every picture from now on, for this connection. No reply if it is accepted. If not: an error packet, and the form set before stays. |
| `picture <K>` | Picture K of the current set again, in the form now set (another size, a quarter turn, going back). The picture sent last is not fetched again. |
| `query [<WORD>]` | Text lines, then an empty line (see below). |

After `format`:

- `search` and `files` start a **numbered set** (at most 65535 pictures)
  and send one of it. `next` sends another: each picture once, in a mixed
  order, then all again in another order. Pictures that cannot be loaded
  are left out.
- `showurl`, `gen`, `gen-gemini` and `video` send a picture that is a set
  by itself, number 1 of 1. `picture 1` sends it again in another form
  without fetching or generating it anew. (`next` after `gen` generates a
  new picture, as before.)
- `gfx <mode>` goes back to the fixed modes and their packets.

The format, the set and its numbers belong to one connection. After a
lost connection a client sends `format` and its search again; the numbers
from before mean nothing.

### The format

`<W>x<H>@<BITS>` and then words, each with an `x` before it, in any order,
in large or small letters. Examples: `320x200@1`, `320x200@4xAtkinson`,
`320x200@8xpalette`, `304x168@1xAtkinsonxinvert`.

- Width up to 640, height up to 480. A row must be whole bytes
  (width × BITS divisible by 8).
- BITS: 1, 2, 4 or 8 bits a dot. Without `palette` the dots are even
  steps of grey, 0 = black.
- A dither method: `FloydSteinberg` (used when none is named), `Atkinson`,
  `JarvisJudiceNinke`, `Stucki`, `Burkes`, `Sierra`, `Bayer4`, `Bayer8`,
  `none`.
- `palette`: the dots are indexes into a palette of 2^BITS colours chosen
  for this picture, which is sent before the picture. Every method works
  with a palette.
- `skip0` (with `palette`): index 0 is not used and is black in the
  palette, as VBXE needs it.
- `invert` (without `palette`): the greys the other way round, 0 = white.
- `wide2`, `wide4`: a dot on the screen is 2 or 4 times as wide as high
  (Atari Graphics 15 and Graphics 9); the picture keeps its shape.

The whole picture is fitted in, as large as it goes, in the middle, black
around it. See-through parts are laid on white.

### Machine modes: `format <NAME>[x<METHOD>]`

For screens with rules of their own. The names and the layout of the bytes
are those of FujiNet's own picture converter (fujinet-firmware,
`lib/image`), so a client can take a picture from either. The dots are not
the same as FujiNet's: the picture is read, fitted and dithered by this
server. Examples: `format c64-hires`, `format apple2-hgrxAtkinson`.

| Name | Screen | Bytes of the image block |
| --- | --- | --- |
| `atari-gr8` | 320 × 192, black and white | 7680: 1 bit a dot, 1 = white |
| `atari-gr9` | 80 × 192, the Atari's 16 greys | 7680: 4 bits a dot, the luminance |
| `atari-gr10` | 80 × 192, 9 colours | 9 colour register values, the darkest first, then 7680: 4 bits a dot, 0 to 8 |
| `atari-gr15` | 160 × 192, 4 colours | 4 colour register values, the darkest first, then 7680: 2 bits a dot |
| `atari-vbxe` | 320 × 192, 256 colours | 768: red, green, blue of each colour as 7 bits in bits 7 to 1, then 61440: a byte a dot |
| `c64-hires` | 320 × 200, two colours in each cell of 8 × 8 | 8000 bitmap (cell after cell, 8 bytes each), then 1000 screen RAM: high nibble the colour of a 1, low nibble of a 0 |
| `apple2-hgr` | 280 × 192, black and white | 8192: the page for $2000; 7 dots a byte, the left one in bit 0, bit 7 clear |
| `apple2-dhgr` | 140 × 192, 16 colours | 16384: the aux page, then the main page; a dot of colour is 4 dots |
| `apple2-dhgr-mono` | 560 × 192, black and white | 16384: the aux page, then the main page |

- In the packed Atari modes the left dot is in the highest bits, as with
  the other formats. Atari colour registers are always even.
- Every dither method works; FloydSteinberg when none is named. No other
  word (`palette`, `invert` ...) and no size goes with a name.
- The whole picture is fitted in with black around it, counting the shape
  of the machine's dots, and its contrast is stretched first (the darkest
  and the lightest hundredth go to black and white), as FujiNet does.
- In the packet the info block has the screen's width and height and
  **0 bits a dot**: that says "a machine's own layout". There is no
  palette block; registers and colour bytes are part of the image block.
- Different from FujiNet: its converter cuts a picture to fill the screen
  by default, knows FloydSteinberg and none only, and has more machines
  (MSX, ZX Spectrum, CoCo, CGA, VGA), which this server does not have yet.

### Packet, version 1.5

The framing of version 1.4, with the graphics mode byte 0:

```
01 05 00 00 <number of blocks>   then per block: <type> <u32 size, low byte first> <data>
```

| Block | Size | Contents |
| --- | --- | --- |
| `0x08` info | 10 | u16 number of this picture, u16 pictures in the set, u16 width, u16 height, u8 bits a dot, u8 1 if a palette block follows (all low byte first) |
| `0x06` palette | 3 × 2^BITS | only with `palette`: red, green, blue for each index |
| `0x09` address | up to 250 | only for a picture from `search` or `showurl`: the web address it was fetched from, plain ASCII without an end mark. `showurl <address>` fetches the same picture again, also on a new connection. Left out if the address is longer or not plain ASCII. Never sent for `files`, `gen` or `video` |
| `0x07` image | W × BITS / 8 × H | rows from the top; in a byte the left dot is in the highest bits; each row starts on a new byte |

A client should skip blocks whose type it does not know.
Errors are the error packet below, with graphics mode 0.

### `query`

| Request | Lines of the reply |
| --- | --- |
| `query` | `YAIL 1.5`, then the words that can follow `query` |
| `query commands` | the commands this server is set up for, one a line (`files` only with `--paths`, `gen` only with a generation package, `video` only with camera support) |
| `query methods` | `<method>;grey,palette`, one a line: what the method works with |
| `query modes [atari \| c64 \| apple2]` | `<name>;<width>;<height>;<bytes>`, one a line: the machine modes, all or one machine's |
| `query format` | `width;8;640`, `height;1;480`, `bits;1,2,4,8`, `words;palette,skip0,invert,wide2,wide4` |
| `query <anything else>` | no lines |

Every line ends with `\r\n`; an empty line ends the reply. The word after
`query` belongs to it, unless that word is a command other than `format`
(`query quit` is a bare `query`, then `quit`).

A server from before 1.5 answers `query` with `OK: ACK!\r\n`: that is how
a client knows one.

### Line ends

Commands may be sent one a line (`\n` or `\r\n`) instead of, or as well
as, several in a row with spaces. A client that uses line ends must end
every command with one: the server then waits for the end of a line that
arrives in pieces. A request without any line end is taken as it comes, as
the Atari client sends it.

## Error packet

A version-1.4 packet with one `0xFF` block whose payload is the UTF-8
error message:

```
01 04 00 <gfx_mode> 01 FF <u32 length> <message bytes>
```

## Text responses (quirk)

Configuration commands (`openai-config`) and the unknown-command ACK reply
with plain text `OK: <message>\r\n` rather than a binary packet. This is
legacy behavior the client tolerates only outside of image streaming.
