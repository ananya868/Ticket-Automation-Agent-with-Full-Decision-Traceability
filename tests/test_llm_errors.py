"""Failure classification in the OpenAI client.

Whether a failure is retried depends entirely on this, so each real exception
type the SDK raises is checked, including the exact rate-limit message the
first evaluation run received.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest

from ticket_agent.config import get_settings
from ticket_agent.domain.enums import ModelTier
from ticket_agent.llm.client import (
    LLMCallError,
    OpenAIStructuredLLM,
    classify_failure,
    redact_identifiers,
)
from ticket_agent.pipeline.extraction import TicketExtraction

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

#: Verbatim from the baseline run that lost two tickets.
REAL_429_MESSAGE = (
    "Error code: 429 - Rate limit reached for gpt-4o in organization org-x on tokens "
    "per min (TPM): Limit 30000, Used 29734, Requested 1189. Please try again in "
    "1.846s. Visit https://platform.openai.com/account/rate-limits to learn more."
)


def status_error(cls, code: int, message: str = "error", headers: dict | None = None):
    response = httpx.Response(code, request=REQUEST, headers=headers or {})
    return cls(message, response=response, body=None)


class TestClassification:
    def test_rate_limit_is_retryable_with_the_hint_parsed_from_the_message(self):
        retryable, after = classify_failure(
            status_error(openai.RateLimitError, 429, REAL_429_MESSAGE)
        )
        assert retryable is True
        assert after == pytest.approx(1.846)

    def test_retry_after_header_wins_over_the_message(self):
        exc = status_error(
            openai.RateLimitError, 429, "try again in 9s", headers={"retry-after-ms": "250"}
        )
        assert classify_failure(exc) == (True, pytest.approx(0.25))

    def test_millisecond_hint_in_the_message(self):
        exc = status_error(openai.RateLimitError, 429, "Please try again in 500ms.")
        assert classify_failure(exc)[1] == pytest.approx(0.5)

    def test_timeout_is_retryable(self):
        assert classify_failure(openai.APITimeoutError(request=REQUEST))[0] is True

    def test_dropped_connection_is_retryable(self):
        exc = openai.APIConnectionError(message="connection reset", request=REQUEST)
        assert classify_failure(exc)[0] is True

    def test_server_errors_are_retryable(self):
        assert classify_failure(status_error(openai.InternalServerError, 500))[0] is True
        assert classify_failure(status_error(openai.APIStatusError, 503))[0] is True

    def test_rejected_credentials_are_not_retried(self):
        assert classify_failure(status_error(openai.AuthenticationError, 401))[0] is False

    def test_bad_request_is_not_retried(self):
        assert classify_failure(status_error(openai.BadRequestError, 400))[0] is False

    def test_an_exhausted_balance_is_not_retried(self):
        """A 429 that can never clear. Waiting cannot add credit."""
        exc = status_error(
            openai.RateLimitError,
            429,
            "Error code: 429 - You have no credits remaining. Add credits to continue "
            "using the API. type: insufficient_quota",
        )
        assert classify_failure(exc) == (False, None)

    def test_a_capacity_rate_limit_is_still_retried(self):
        """The distinction matters: one clears on its own, the other does not."""
        assert classify_failure(status_error(openai.RateLimitError, 429, REAL_429_MESSAGE))[0]

    def test_unrelated_exceptions_are_not_retried(self):
        assert classify_failure(ValueError("nope")) == (False, None)


class _RaisingClient:
    def __init__(self, exc: BaseException) -> None:
        def parse(**_):
            raise exc

        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=parse))


class TestClientWrapsFailures:
    def test_rate_limit_surfaces_as_a_retryable_call_error(self):
        llm = OpenAIStructuredLLM(
            client=_RaisingClient(status_error(openai.RateLimitError, 429, REAL_429_MESSAGE))
        )
        with pytest.raises(LLMCallError) as info:
            llm.complete(
                system="s",
                user="u",
                schema=TicketExtraction,
                model="gpt-4o",
                tier=ModelTier.PREMIUM,
            )
        assert info.value.retryable is True
        assert info.value.retry_after == pytest.approx(1.846)

    def test_auth_failure_surfaces_as_non_retryable(self):
        llm = OpenAIStructuredLLM(
            client=_RaisingClient(status_error(openai.AuthenticationError, 401))
        )
        with pytest.raises(LLMCallError) as info:
            llm.complete(
                system="s",
                user="u",
                schema=TicketExtraction,
                model="gpt-4o-mini",
                tier=ModelTier.CHEAP,
            )
        assert info.value.retryable is False

    @pytest.mark.skipif(not get_settings().openai_api_key, reason="OPENAI_API_KEY not set")
    def test_sdk_retries_are_switched_off(self):
        """Hidden SDK retries cannot be counted, timed, or attributed."""
        assert OpenAIStructuredLLM()._client.max_retries == 0


class TestRedaction:
    #: A made-up identifier with the real shape. Never put a real one here.
    FAKE_ORG = "org-AbCdEfGhIjKlMnOpQrStUvWx"

    def test_org_id_never_reaches_the_error_message(self):
        message = REAL_429_MESSAGE.replace("org-x", self.FAKE_ORG)
        llm = OpenAIStructuredLLM(
            client=_RaisingClient(status_error(openai.RateLimitError, 429, message))
        )
        with pytest.raises(LLMCallError) as info:
            llm.complete(
                system="s",
                user="u",
                schema=TicketExtraction,
                model="gpt-4o",
                tier=ModelTier.PREMIUM,
            )
        assert self.FAKE_ORG not in str(info.value)
        assert "org-REDACTED" in str(info.value)
        # Redaction must not break the retry hint parsed from the same text.
        assert info.value.retry_after == pytest.approx(1.846)

    def test_short_org_like_words_are_left_alone(self):
        assert redact_identifiers("see org-x and org-chart") == "see org-x and org-chart"
