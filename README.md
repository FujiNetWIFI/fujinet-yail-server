# YAIL (Yet Another Image Loader) Image Server

## About

This is the image server that streams images to the YAIL client running on a
FujiNet-equipped Atari 8-bit computer. The server does the heavy lifting:
finding or generating the image, converting it to the requested native
graphics format (Graphics 8, Graphics 9, or VBXE), and streaming it over TCP.

The wire protocol is documented in [PROTOCOL.md](PROTOCOL.md).

## Features

- **Image search**: `search` finds images via the DDGS metasearch package
- **AI image generation**: OpenAI (`gpt-image-2` by default, `gpt-image-1`) and
  Google Gemini (`gemini-2.5-flash-image` and other image-capable models)
- **Local image streaming**: serve a directory of images with `--paths`
- **Direct URLs**: `showurl` streams a specific image URL
- **Webcam streaming**: optional, via pygame (`[camera]` extra)
- **Multiple graphics modes**: Graphics 8 (320×220 dithered), Graphics 9
  (80×220, 16 luminances), and VBXE (320×240, 256 colors)
- **Any picture form a client asks for**: `format 320x200@1xAtkinson` sets the
  size, the bits a dot and the dither method; `query` tells what the server can do

## Installation

Requires Python 3.10+.

```bash
python3 -m venv venv
source venv/bin/activate
pip install ".[gen]"          # core + OpenAI/Gemini generation
# optional extras: [camera] for webcam support, [netinfo] for interface listing
```

## Running

```bash
# Stream images from a local directory
yail-server --paths /path/to/images --loglevel INFO

# Choose a port (default 5556)
yail-server --paths test_images --port 5556

# Image generation with OpenAI
yail-server --gen-model gpt-image-2   # reads OPENAI_API_KEY from .env

# Image generation with Google Gemini (requires GEMINI_API_KEY)
yail-server --gen-model gemini
```

`python -m yail` works as an alternative to the `yail-server` script.

## Server commands

Commands the server accepts from clients (see PROTOCOL.md for details):

- `search "<terms>"` — search for images and stream a random result
- `gen <model> "<prompt>"` — generate an image with the given model
- `gen-gemini "<prompt>"` — generate with the default Gemini model
- `showurl <url>` — stream a specific image URL
- `files` — stream a random image from `--paths`
- `video` — stream a webcam frame
- `next` — repeat the previous operation (new result/frame/regeneration)
- `gfx <mode>` — set the graphics mode (2 = Graphics 8, 4 = Graphics 9, 16 = VBXE)
- `format <W>x<H>@<bits>[x<word>...]` — set the form of all following pictures
  (for example `320x200@1`, `320x200@4xAtkinson`, `320x200@8xpalette`)
- `format <name>[x<method>]` — a machine's own screen: `atari-gr8`, `-gr9`, `-gr10`, `-gr15`,
  `-vbxe`, `c64-hires`, `apple2-hgr`, `-dhgr`, `-dhgr-mono` (the byte layouts of FujiNet's converter)
- `picture <k>` — after `format`: picture k of the current set once more
- `query [commands | methods | format | modes]` — what this server can do, as text
- `openai-config [param] [value]` — get/set generation settings
- `quit` — end the session

## Configuration

Settings precedence (lowest to highest): process environment, env file,
command-line arguments.

Copy `deployment/env.example` to `.env` in the working directory (or pass
`--env-file path`):

```bash
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here_if_needed
GEN_MODEL=gpt-image-2     # gpt-image-2, gpt-image-1, gemini, ...
OPENAI_SIZE=1024x1024     # 1024x1024, 1536x1024, 1024x1536, auto
OPENAI_QUALITY=medium     # low|medium|high|auto
```

### API keys

- OpenAI models (`gpt-image-*`): [OpenAI API keys](https://platform.openai.com/api-keys)
- Gemini models: [Google AI Studio](https://aistudio.google.com/)

Model routing is automatic: names starting with `gpt-` use the OpenAI API
(`dall-e-*` names, which OpenAI has retired, are mapped to `gpt-image-2` so
older clients keep working); names containing `gemini` use the Google Gemini API (`gemini`
alone selects `gemini-2.5-flash-image`).

## Deployment

The `deployment` directory deploys the server as a systemd service on Linux:

- `fujinet-yail.service` — systemd unit running the venv's `yail-server`
- `deploy.sh` — installs to `/opt/fujinet-yail-server`, creates the venv,
  installs the package, sets up `.env`, and enables the service
- `env.example` — example environment configuration
- `test_service.sh`, `test_gen_command.py`, `test_image_gen.py` — test scripts

```bash
cd deployment
sudo ./deploy.sh
sudo systemctl status fujinet-yail
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

The test suite includes golden-bytes regression tests (`tests/golden/`)
that pin the wire format to the exact output of the pre-2.0 server, plus
command-handling tests that exercise a live `ClientSession` over a
socketpair. If you touch `yail/imaging.py` or `yail/protocol.py`, the
golden tests are the contract with client binaries already in the wild.
