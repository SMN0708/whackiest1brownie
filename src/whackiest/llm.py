"""Lightweight, zero-dependency Gemini REST API client."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from .config import get_gemini_api_key, get_gemini_model

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiError(RuntimeError):
    """Raised when the Gemini API cannot be reached or returns an invalid response."""


class GeminiClient:
    """Minimal REST client for Google's Gemini API using Python stdlib only."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 45,
    ) -> None:
        self.api_key = api_key or get_gemini_api_key()
        self.model = model or get_gemini_model()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        response_mime_type: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Send a generation request to Gemini and return the text response."""
        if not self.api_key:
            raise GeminiError("GEMINI_API_KEY is not set.")

        model_path = urllib.parse.quote(self.model, safe="-_.")
        url = f"{GEMINI_API_BASE}/{model_path}:generateContent?key={urllib.parse.quote(self.api_key, safe='')}"

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if response_mime_type:
            payload["generationConfig"]["responseMimeType"] = response_mime_type

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise GeminiError(f"Gemini HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise GeminiError(f"Gemini network error: {exc.reason}") from exc
        except TimeoutError as exc:
            raise GeminiError("Gemini request timed out.") from exc

        try:
            parsed = json.loads(raw)
            candidates = parsed.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                raise GeminiError("Gemini returned an empty response.")
            return text
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise GeminiError(f"Unexpected Gemini response format: {raw[:300]}") from exc

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """Request structured JSON output from Gemini and parse it."""
        text = self.generate(
            prompt,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=temperature,
        )
        cleaned = _strip_code_fences(text)
        try:
            result = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise GeminiError(f"Failed to parse JSON from Gemini: {cleaned[:300]}") from exc
        if not isinstance(result, dict):
            raise GeminiError("Expected a JSON object from Gemini.")
        return result


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped
