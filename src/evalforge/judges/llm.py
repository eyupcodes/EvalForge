"""LLM-as-judge with a strict JSON verdict contract."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from evalforge.judges.deterministic import check_threshold
from evalforge.models import Case, Verdict

SYSTEM_PROMPT = (
    "You are a strict evaluator. Score the RESPONSE against the RUBRIC. "
    "Reply with only a JSON object: "
    '{"score": <number between 0 and 1>, "reason": "<one sentence>"}.'
)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class JudgeOutputError(ValueError):
    """The judge model did not return a valid verdict."""


class JudgeClient(Protocol):
    """Anything that turns a system and user prompt into a completion."""

    def complete(self, system: str, user: str) -> str: ...


@dataclass
class OpenAICompatibleClient:
    """Minimal client for any OpenAI-compatible /chat/completions endpoint."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 60.0
    transport: httpx.BaseTransport | None = None
    max_retries: int = 3
    backoff: float = 1.0
    max_retry_delay: float = 60.0
    sleep: Callable[[float], None] = time.sleep

    def complete(self, system: str, user: str) -> str:
        # Keys pasted from files often carry a trailing newline or CRLF, which is
        # an illegal header value; strip them rather than fail on every request.
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"set {self.api_key_env} to call {self.base_url}")
        if any(ch.isspace() or not ch.isprintable() for ch in api_key):
            # Retrying cannot fix this, so fail before sending anything.
            raise RuntimeError(
                f"{self.api_key_env} contains whitespace or control characters"
            )
        with httpx.Client(timeout=self.timeout, transport=self.transport) as http:
            for attempt in range(self.max_retries + 1):
                try:
                    response = http.post(
                        f"{self.base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={
                            "model": self.model,
                            "temperature": 0,
                            "messages": [
                                {"role": "system", "content": system},
                                {"role": "user", "content": user},
                            ],
                        },
                    )
                except httpx.TransportError:
                    if attempt == self.max_retries:
                        raise
                    self.sleep(self._delay(attempt, None))
                    continue
                if (
                    response.status_code in RETRY_STATUSES
                    and attempt < self.max_retries
                ):
                    self.sleep(self._delay(attempt, response))
                    continue
                response.raise_for_status()
                return self._content(response)
        raise AssertionError("unreachable")  # pragma: no cover

    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        """Seconds to wait before retrying, never more than ``max_retry_delay``.

        Uses ``Retry-After`` when it is a finite number of seconds or an HTTP date,
        else exponential backoff.
        """
        delay: float = self.backoff * 2.0**attempt
        if response is not None:
            header = _retry_after_seconds(response.headers.get("Retry-After"))
            if header is not None:
                delay = header
        return min(delay, self.max_retry_delay)

    def _content(self, response: httpx.Response) -> str:
        body: object = None
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError) as exc:
            detail = _error_message(body)
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"unexpected response from {self.base_url}: no completion in reply"
                f"{suffix}"
            ) from exc
        if isinstance(content, list):
            # Some servers return typed parts: [{"type": "text", "text": "..."}].
            parts = [
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            content = "".join(parts) if parts else None
        if not isinstance(content, str):
            raise RuntimeError(
                f"unexpected response from {self.base_url}: empty completion"
            )
        return content


def _error_message(body: object) -> str | None:
    """The ``error`` text of an OpenAI-style error reply, if there is one."""
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        message = error.get("message")
        return str(message) if message else None
    return error if isinstance(error, str) and error else None


def _retry_after_seconds(value: str | None) -> float | None:
    """Seconds named by a ``Retry-After`` value, or ``None`` if unusable.

    Accepts a number of seconds or an HTTP date; a date in the past means "now".
    """
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = when.timestamp() - time.time()
    return max(0.0, seconds) if math.isfinite(seconds) else None


def build_prompt(case: Case, rubric: str) -> str:
    """Render the user prompt the judge model sees."""
    parts = [f"RUBRIC:\n{rubric}", f"QUESTION:\n{case.input}"]
    if case.context:
        parts.append("CONTEXT:\n" + "\n---\n".join(case.context))
    if case.reference is not None:
        parts.append(f"REFERENCE ANSWER:\n{case.reference}")
    parts.append(f"RESPONSE:\n{case.output}")
    return "\n\n".join(parts)


def _embedded_object(text: str) -> object | None:
    """First JSON object inside prose, preferring one that has a ``score``."""
    decoder = json.JSONDecoder()
    first: dict[str, object] | None = None
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            if "score" in value:
                return value
            first = first or value
    return first


def parse_verdict(raw: str) -> tuple[float, str]:
    """Extract (score, reason) from a model reply or raise JudgeOutputError.

    The reply may be bare JSON, JSON in a ``` fence, or a JSON object surrounded
    by prose ("Here is my verdict: {...}").
    """
    fenced = _FENCED.search(raw)
    text = fenced.group(1) if fenced else raw.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        data = _embedded_object(raw)
        if data is None:
            raise JudgeOutputError(f"judge reply is not JSON: {raw[:120]!r}") from exc
    if not isinstance(data, dict):
        raise JudgeOutputError("judge reply must be a JSON object")
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise JudgeOutputError(f"score must be a number, got {score!r}")
    if not 0 <= score <= 1:
        raise JudgeOutputError(f"score must be within [0, 1], got {score}")
    reason = data.get("reason")
    return float(score), "" if reason is None else str(reason)


@dataclass
class LLMJudge:
    """Scores a case with a judge model; malformed replies are retried, then raised."""

    client: JudgeClient
    rubric: str
    threshold: float = 0.5
    max_attempts: int = 2
    name: str = "llm_judge"

    def __post_init__(self) -> None:
        check_threshold(self.threshold)
        if self.max_attempts < 1:
            raise ValueError(
                f"max_attempts must be at least 1, got {self.max_attempts}"
            )

    def judge(self, case: Case) -> Verdict:
        prompt = build_prompt(case, self.rubric)
        last_error: JudgeOutputError | None = None
        for _ in range(self.max_attempts):
            try:
                score, reason = parse_verdict(
                    self.client.complete(SYSTEM_PROMPT, prompt)
                )
            except JudgeOutputError as exc:
                last_error = exc
                continue
            return Verdict(
                case_id=case.id,
                judge=self.name,
                score=score,
                passed=score >= self.threshold,
                reason=reason,
            )
        raise JudgeOutputError(
            f"{self.name} failed on case {case.id!r} after {self.max_attempts} "
            f"attempts: {last_error}"
        )
