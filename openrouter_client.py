"""Minimal OpenRouter chat-completions client using the standard library."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
REQUEST_TIMEOUT_SECONDS = 90


class OpenRouterConfigurationError(ValueError):
    """Raised when required OpenRouter configuration is missing."""


class OpenRouterError(RuntimeError):
    """Raised when the OpenRouter request or response is invalid."""


@dataclass(frozen=True)
class OpenRouterSettings:
    api_key: str
    model: str = DEFAULT_OPENROUTER_MODEL

    @classmethod
    def from_environment(cls) -> "OpenRouterSettings":
        load_dotenv(
            dotenv_path=Path(__file__).resolve().with_name(".env"),
            override=False,
        )
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key == "your_openrouter_api_key_here":
            raise OpenRouterConfigurationError(
                "Set OPENROUTER_API_KEY in the root .env file or environment."
            )
        model = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
        if not model:
            raise OpenRouterConfigurationError("OPENROUTER_MODEL must not be empty.")
        return cls(api_key=api_key, model=model)


def create_chat_completion(
    settings: OpenRouterSettings,
    messages: list[dict[str, str]],
) -> str:
    request_body = json.dumps(
        {
            "model": settings.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 1000,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        OPENROUTER_ENDPOINT,
        data=request_body,
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "NexaCore HybridRAG",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = _error_details(error)
        raise OpenRouterError(
            f"OpenRouter returned HTTP {error.code}: {details}"
        ) from error
    except (TimeoutError, URLError) as error:
        raise OpenRouterError(f"Could not reach OpenRouter: {error}") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OpenRouterError("OpenRouter returned an invalid JSON response.") from error

    if not isinstance(payload, dict):
        raise OpenRouterError("OpenRouter returned an unexpected response shape.")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise OpenRouterError("OpenRouter response did not contain a completion.")

    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise OpenRouterError("OpenRouter response did not contain a message.")
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        text = "".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ).strip()
        if text:
            return text
    raise OpenRouterError("OpenRouter returned an empty answer.")


def _error_details(error: HTTPError) -> str:
    try:
        body = error.read().decode("utf-8")
        payload: Any = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, OSError):
        return "request failed"
    if isinstance(payload, dict):
        error_value = payload.get("error")
        if isinstance(error_value, dict):
            message = error_value.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()[:500]
    return "request failed"
