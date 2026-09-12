"""Langfuse instrumentation, and the rules that keep it from mattering too much.

This is engineering observability: cost, latency, tokens, which node did what.
It is deliberately not the audit trail. The traceability store is the record
that has to be correct and complete; Langfuse is a dashboard. So:

* **Off unless asked.** A bare `Tracer()` does nothing. Callers that want
  tracing build one with `Tracer.from_settings()`. A library that starts
  talking to a tracing server because a key happens to sit in a .env file
  would make every unit test depend on a network service.
* **Never load-bearing.** Every call into the SDK is wrapped, so a backend
  that is down, slow or misconfigured cannot fail a ticket.
* **Never in the way of an error.** The span context manager yields exactly
  once and re-raises whatever the body raised, so a failure inside a node
  propagates unchanged.

The SDK is v4, where spans come from `start_as_current_observation`. Older
examples showing `start_as_current_span` do not work on this version.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from ticket_agent.config import Settings, get_settings


class NullSpan:
    """Stands in for a span when tracing is off. Accepts everything, does nothing."""

    def update(self, **_: Any) -> None:
        return None

    def score(self, **_: Any) -> None:
        return None


class Tracer:
    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Tracer:
        """A tracer that reports, when keys are configured and the SDK loads."""
        settings = settings or get_settings()
        if not settings.langfuse_enabled:
            return cls()
        try:
            from langfuse import Langfuse

            return cls(
                Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            )
        except Exception:
            # Bad keys, wrong host, SDK missing: no tracing, not a broken
            # pipeline.
            return cls()

    @contextmanager
    def span(self, name: str, **attributes: Any):
        """Open a span, or hand back a no-op that behaves the same way.

        Yields once on every path. Yielding a second time after catching an
        error from the body raises "generator didn't stop after throw()" and
        swallows the original exception, which is exactly what instrumentation
        must never do.
        """
        if not self.enabled:
            yield NullSpan()
            return

        manager = None
        span: Any = NullSpan()
        try:
            manager = self._client.start_as_current_observation(name=name, as_type="span")
            span = manager.__enter__()
            if attributes:
                try:
                    span.update(input=attributes)
                except Exception:
                    pass
        except Exception:
            manager = None
            span = NullSpan()

        try:
            yield span
        finally:
            if manager is not None:
                try:
                    manager.__exit__(None, None, None)
                except Exception:
                    pass

    def flush(self) -> None:
        if not self.enabled:
            return
        try:
            self._client.flush()
        except Exception:
            pass


def record(span: Any, **fields: Any) -> None:
    """Attach output to a span without ever raising."""
    try:
        span.update(output=fields)
    except Exception:
        pass
