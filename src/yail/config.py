"""Configuration for the YAIL server and its image-generation backends.

Settings precedence (lowest to highest): process environment, env file
(server/env or .env via python-dotenv), command-line arguments.
"""
import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_PORT = 5556
DEFAULT_EXTENSIONS = [".jpg", ".jpeg", ".gif", ".png"]


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    paths: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=lambda: list(DEFAULT_EXTENSIONS))
    camera: str | None = None
    enable_camera: bool = False


class ImageGenConfig:
    """Validated settings for the image-generation backends."""

    OPENAI_MODEL_PREFIXES = ["dall-e-", "gpt-"]
    GEMINI_MODEL_PREFIXES = ["gemini"]

    # DALL-E 2/3 have been retired by OpenAI; the gpt-image models replace them.
    # "dall-e-*" names are still accepted (older clients send them) and mapped
    # to DEFAULT_MODEL.
    RETIRED_OPENAI_PREFIXES = ["dall-e-"]
    DEFAULT_MODEL = "gpt-image-2"
    DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-image"
    DEFAULT_SIZE = "1024x1024"
    DEFAULT_QUALITY = "medium"
    DEFAULT_STYLE = "vivid"

    # gpt-image sizes and qualities.  Style is kept for config compatibility
    # but the gpt-image models ignore it.
    VALID_SIZES = ["1024x1024", "1536x1024", "1024x1536", "auto"]
    VALID_QUALITIES = ["low", "medium", "high", "auto"]
    VALID_STYLES = ["vivid", "natural"]

    # Legacy DALL-E values are still accepted and mapped onto gpt-image ones.
    LEGACY_SIZE_MAP = {"1792x1024": "1536x1024", "1024x1792": "1024x1536",
                       "256x256": "1024x1024", "512x512": "1024x1024"}
    LEGACY_QUALITY_MAP = {"standard": "medium", "hd": "high"}

    def __init__(self) -> None:
        self.model = os.environ.get("GEN_MODEL", os.environ.get("OPENAI_MODEL", self.DEFAULT_MODEL))

        # A bare "gemini" means "the default Gemini image model".
        if self.model.lower() == "gemini":
            self.model = self.DEFAULT_GEMINI_MODEL
            logger.info(f"Generic 'gemini' resolved to: {self.model}")

        self.size = os.environ.get("OPENAI_SIZE", self.DEFAULT_SIZE)
        self.quality = os.environ.get("OPENAI_QUALITY", self.DEFAULT_QUALITY)
        self.style = os.environ.get("OPENAI_STYLE", self.DEFAULT_STYLE)
        self.api_key = os.environ.get("OPENAI_API_KEY")
        self.gemini_api_key = os.environ.get("GEMINI_API_KEY")
        self.system_prompt = os.environ.get(
            "OPENAI_SYSTEM_PROMPT",
            "You are an image generation assistant. Generate an image based on the user's description.",
        )

        logger.info(f"ImageGenConfig initialized with model: {self.model}")
        logger.info(f"OPENAI_API_KEY: {'set' if self.api_key else 'not set'}, "
                    f"GEMINI_API_KEY: {'set' if self.gemini_api_key else 'not set'}")

        if not self.is_valid_model(self.model):
            logger.warning(f"Unknown model format: {self.model}. Using default: {self.DEFAULT_MODEL}")
            self.model = self.DEFAULT_MODEL
        self.model = self.resolve_model(self.model)

        size = self.normalize_size(self.size)
        if size is None:
            logger.warning(f"Invalid OPENAI_SIZE: {self.size}. Using default: {self.DEFAULT_SIZE}")
            size = self.DEFAULT_SIZE
        self.size = size

        quality = self.normalize_quality(self.quality)
        if quality is None:
            logger.warning(f"Invalid OPENAI_QUALITY: {self.quality}. Using default: {self.DEFAULT_QUALITY}")
            quality = self.DEFAULT_QUALITY
        self.quality = quality

        if self.style not in self.VALID_STYLES:
            logger.warning(f"Invalid OPENAI_STYLE: {self.style}. Using default: {self.DEFAULT_STYLE}")
            self.style = self.DEFAULT_STYLE

    def resolve_model(self, model: str) -> str:
        """Map a retired model name (dall-e-*) to DEFAULT_MODEL."""
        if any(model.lower().startswith(p) for p in self.RETIRED_OPENAI_PREFIXES):
            logger.warning(f"{model} has been retired by OpenAI. Using {self.DEFAULT_MODEL} instead.")
            return self.DEFAULT_MODEL
        return model

    def normalize_size(self, size: str) -> str | None:
        """Return the gpt-image size for `size` (mapping legacy values), or None if invalid."""
        size = self.LEGACY_SIZE_MAP.get(size, size)
        return size if size in self.VALID_SIZES else None

    def normalize_quality(self, quality: str) -> str | None:
        """Return the gpt-image quality for `quality` (mapping legacy values), or None if invalid."""
        quality = self.LEGACY_QUALITY_MAP.get(quality, quality)
        return quality if quality in self.VALID_QUALITIES else None

    def is_valid_model(self, model: str) -> bool:
        if not model:
            return False
        prefixes = self.OPENAI_MODEL_PREFIXES + self.GEMINI_MODEL_PREFIXES
        return any(model.lower().startswith(p.lower()) for p in prefixes)

    def is_openai_model(self, model: str | None = None) -> bool:
        model = model or self.model
        return any(model.lower().startswith(p.lower()) for p in self.OPENAI_MODEL_PREFIXES)

    def is_gemini_model(self, model: str | None = None) -> bool:
        model = model or self.model
        return "gemini" in model.lower()

    def set_model(self, model: str) -> bool:
        if model and model.lower() == "gemini":
            model = self.DEFAULT_GEMINI_MODEL
        if self.is_valid_model(model):
            model = self.resolve_model(model)
            self.model = model
            logger.info(f"Model set to: {model}")
            return True
        logger.warning(f"Invalid model: {model}. Model must start with one of: "
                       f"{', '.join(self.OPENAI_MODEL_PREFIXES + self.GEMINI_MODEL_PREFIXES)}")
        return False

    def set_size(self, size: str) -> bool:
        normalized = self.normalize_size(size)
        if normalized:
            self.size = normalized
            logger.info(f"Size set to: {normalized}")
            return True
        logger.warning(f"Invalid size: {size}. Valid options are: {', '.join(self.VALID_SIZES)}")
        return False

    def set_quality(self, quality: str) -> bool:
        normalized = self.normalize_quality(quality)
        if normalized:
            self.quality = normalized
            logger.info(f"Quality set to: {normalized}")
            return True
        logger.warning(f"Invalid quality: {quality}. Valid options are: {', '.join(self.VALID_QUALITIES)}")
        return False

    def set_style(self, style: str) -> bool:
        if style in self.VALID_STYLES:
            self.style = style
            logger.info(f"Style set to: {style}")
            return True
        logger.warning(f"Invalid style: {style}. Valid options are: {', '.join(self.VALID_STYLES)}")
        return False

    def set_api_key(self, api_key: str) -> None:
        self.api_key = api_key
        logger.info("API key updated")

    def set_system_prompt(self, system_prompt: str) -> bool:
        self.system_prompt = system_prompt
        logger.info(f"System prompt updated: {system_prompt}")
        return True

    def __str__(self) -> str:
        return (f"ImageGenConfig(model={self.model}, size={self.size}, "
                f"quality={self.quality}, style={self.style})")
