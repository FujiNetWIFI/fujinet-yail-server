"""OpenAI image generation with the gpt-image models (gpt-image-2 by default).

DALL-E 2/3 have been retired by OpenAI; requests naming them are mapped to
ImageGenConfig.DEFAULT_MODEL.
"""
import base64
import logging
import os
import time
import traceback

from yail.config import ImageGenConfig

logger = logging.getLogger(__name__)

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI library not available. Install with: pip install openai")

GENERATED_DIR = "generated_images"


def _save_b64_image(b64_data: str, prefix: str) -> str:
    os.makedirs(GENERATED_DIR, exist_ok=True)
    path = os.path.join(GENERATED_DIR, f"{prefix}-{int(time.time())}.png")
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64_data))
    return os.path.abspath(path)


def generate_image_with_openai(prompt: str, gen_config: ImageGenConfig,
                               model: str | None = None) -> str | None:
    """Generate an image with OpenAI; return a URL or a local file path."""
    if not OPENAI_AVAILABLE:
        logger.error("OpenAI library not available. Install with: pip install openai")
        return None

    api_key = gen_config.api_key
    # Clients may still ask for a retired dall-e-* model by name.
    model = gen_config.resolve_model(model or gen_config.model)
    size = gen_config.normalize_size(gen_config.size) or "auto"
    quality = gen_config.normalize_quality(gen_config.quality) or "auto"

    if not api_key:
        logger.error("OpenAI API key not provided. Set OPENAI_API_KEY.")
        return None

    try:
        logger.info(f"Generating image with OpenAI model: {model}, prompt: '{prompt}'")
        client = openai.OpenAI(api_key=api_key)

        # gpt-image models don't accept response_format or style.
        response = client.images.generate(
            model=model, prompt=prompt, size=size, quality=quality, n=1,
        )

        data = response.data[0]
        if getattr(data, "url", None):
            logger.info(f"Image generated successfully with OpenAI: {data.url}")
            return data.url
        if not getattr(data, "b64_json", None):
            logger.error("OpenAI response contained neither an image URL nor image data")
            return None

        path = _save_b64_image(data.b64_json, "openai")
        logger.info(f"Image generated successfully with OpenAI: {path}")
        return path

    except Exception as e:
        logger.error(f"Error generating image with OpenAI: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return None
