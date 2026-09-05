"""Verify every runtime dependency is actually reachable before we build against it.

Stdlib only, so this runs before any project dependency is installed:

    python scripts/check_infra.py

Exit code is 0 when every required check passes, 1 otherwise. Optional checks
(Langfuse) are reported but do not fail the run.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT = 3.0
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env() -> None:
    """Minimal .env loader, avoids a python-dotenv dependency for this script."""
    if not ENV_PATH.exists():
        return
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        # Tolerate `KEY = "value"` as well as the canonical `KEY=value`.
        value = value.strip().strip("\"'")
        os.environ.setdefault(key.strip(), value)


def check_http(url: str) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as resp:
            body = resp.read(200).decode("utf-8", "replace").strip()
            return 200 <= resp.status < 400, f"HTTP {resp.status} {body[:60]}"
    except urllib.error.HTTPError as exc:
        # A 4xx from a live service still proves it is listening.
        return exc.code < 500, f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def check_redis(host: str, port: int, password: str | None) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=TIMEOUT) as sock:
            sock.settimeout(TIMEOUT)
            if password:
                sock.sendall(f"AUTH {password}\r\n".encode())
                auth = sock.recv(128).decode("utf-8", "replace")
                if not auth.startswith("+OK"):
                    return False, f"AUTH rejected: {auth.strip()}"
            sock.sendall(b"PING\r\n")
            pong = sock.recv(128).decode("utf-8", "replace").strip()
            return pong == "+PONG", pong or "no reply"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def check_langfuse_auth(host: str) -> tuple[bool, str]:
    """Actually authenticate, rather than only checking the keys are non-empty.

    A present but wrong key pair looks identical to a correct one until the
    first trace is silently dropped, so verify it here.
    """
    public = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    secret = os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not (public and secret):
        return False, "create a project in the Langfuse UI, then paste the keys"

    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    req = urllib.request.Request(
        f"{host}/api/public/projects", headers={"Authorization": f"Basic {token}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        names = [p.get("name", "?") for p in payload.get("data", [])]
        return True, f"authenticated, project(s): {', '.join(names) or 'none'}"
    except urllib.error.HTTPError as exc:
        return False, f"rejected with HTTP {exc.code}, check the key pair"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def redis_parts() -> tuple[str, int, str | None]:
    """Parse REDIS_URL of the form redis://[:password@]host:port[/db]."""
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    rest = url.split("://", 1)[-1].split("/", 1)[0]
    password = None
    if "@" in rest:
        creds, rest = rest.rsplit("@", 1)
        password = creds.split(":", 1)[-1] or None
    host, _, port = rest.partition(":")
    return host or "localhost", int(port or 6379), password


def main() -> int:
    load_env()

    qdrant = os.environ.get("QDRANT_URL", "http://localhost:6333").rstrip("/")
    langfuse = os.environ.get("LANGFUSE_HOST", "http://localhost:3000").rstrip("/")
    host, port, password = redis_parts()

    checks: list[tuple[str, bool, tuple[bool, str]]] = [
        ("Qdrant", True, check_http(f"{qdrant}/readyz")),
        ("Redis", True, check_redis(host, port, password)),
        (
            "OpenAI API key",
            True,
            (
                bool(os.environ.get("OPENAI_API_KEY")),
                "set" if os.environ.get("OPENAI_API_KEY") else "missing from env and .env",
            ),
        ),
        ("Langfuse", False, check_http(f"{langfuse}/api/public/health")),
        ("Langfuse keys", False, check_langfuse_auth(langfuse)),
    ]

    failed_required = 0
    for name, required, (ok, detail) in checks:
        if ok:
            mark = "PASS"
        elif required:
            mark = "FAIL"
            failed_required += 1
        else:
            mark = "SKIP"
        print(f"[{mark}] {name:<18} {detail}")

    print()
    if failed_required:
        print(f"{failed_required} required check(s) failed.")
        print("Start the stack with: docker compose --profile core up -d")
        return 1
    print("All required dependencies reachable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
