"""ImageGenConfig validation and environment handling tests."""
import pytest

from yail.config import ImageGenConfig


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("GEN_MODEL", "OPENAI_MODEL", "OPENAI_SIZE", "OPENAI_QUALITY",
                "OPENAI_STYLE", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    cfg = ImageGenConfig()
    assert cfg.model == "gpt-image-2"
    assert cfg.size == "1024x1024"
    assert cfg.quality == "medium"
    assert cfg.style == "vivid"


def test_env_model(monkeypatch):
    monkeypatch.setenv("GEN_MODEL", "gpt-image-1")
    assert ImageGenConfig().model == "gpt-image-1"


def test_bare_gemini_resolves_to_default_image_model(monkeypatch):
    monkeypatch.setenv("GEN_MODEL", "gemini")
    cfg = ImageGenConfig()
    assert cfg.model == ImageGenConfig.DEFAULT_GEMINI_MODEL
    assert cfg.is_gemini_model()


def test_invalid_model_falls_back(monkeypatch):
    monkeypatch.setenv("GEN_MODEL", "stable-diffusion-9000")
    assert ImageGenConfig().model == "gpt-image-2"


def test_retired_dalle_models_map_to_default(monkeypatch):
    monkeypatch.setenv("GEN_MODEL", "dall-e-3")
    monkeypatch.setenv("OPENAI_SIZE", "1792x1024")
    monkeypatch.setenv("OPENAI_QUALITY", "hd")
    cfg = ImageGenConfig()
    assert cfg.model == "gpt-image-2"
    assert cfg.size == "1536x1024"
    assert cfg.quality == "high"
    assert cfg.set_model("dall-e-2")
    assert cfg.model == "gpt-image-2"


def test_model_routing():
    cfg = ImageGenConfig()
    assert cfg.is_openai_model("dall-e-2")
    assert cfg.is_openai_model("gpt-image-1")
    assert cfg.is_gemini_model("gemini-2.5-flash-image")
    assert not cfg.is_gemini_model("dall-e-3")


def test_set_size_validates_and_maps_legacy():
    cfg = ImageGenConfig()
    assert cfg.set_size("1536x1024")
    assert cfg.set_size("1792x1024")           # legacy DALL-E size, mapped
    assert cfg.size == "1536x1024"
    assert not cfg.set_size("640x480")


def test_set_quality_validates_and_maps_legacy():
    cfg = ImageGenConfig()
    assert cfg.set_quality("high")
    assert cfg.set_quality("standard")         # legacy DALL-E quality, mapped
    assert cfg.quality == "medium"
    assert not cfg.set_quality("ultra")


def test_openai_backend_maps_retired_model(monkeypatch):
    import base64
    from types import SimpleNamespace
    from yail.gen import openai_backend

    calls = {}

    class FakeImages:
        def generate(self, **kwargs):
            calls.update(kwargs)
            return SimpleNamespace(data=[SimpleNamespace(url=None, b64_json=base64.b64encode(b"png").decode())])

    class FakeClient:
        def __init__(self, api_key):
            self.images = FakeImages()

    monkeypatch.setattr(openai_backend.openai, "OpenAI", FakeClient)
    monkeypatch.setattr(openai_backend, "_save_b64_image", lambda data, prefix: "/tmp/fake.png")
    cfg = ImageGenConfig()
    cfg.set_api_key("test")
    assert openai_backend.generate_image_with_openai("a rocket", cfg, model="dall-e-3") == "/tmp/fake.png"
    assert calls["model"] == "gpt-image-2"
    assert "response_format" not in calls and "style" not in calls


def test_set_system_prompt_returns_true():
    # The legacy implementation returned None, which made the server report
    # an error to the client even when the prompt was set successfully.
    cfg = ImageGenConfig()
    assert cfg.set_system_prompt("draw like it's 1979") is True
    assert cfg.system_prompt == "draw like it's 1979"
