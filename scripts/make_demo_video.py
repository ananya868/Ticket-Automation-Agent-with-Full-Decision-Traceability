"""Record the narrated demo video in one command.

    python scripts/make_demo_video.py            # full build
    python scripts/make_demo_video.py --samples  # just the voice samples

What it does, in order: speaks every line with edge-tts and measures it,
builds a timeline from those measurements, mixes one audio track, drives the
page through that timeline while capturing frames from Chrome, and joins the
two with ffmpeg.

The voice is measured first and the picture follows it. Nothing is ever sped
up to fit a target length: if the result is too long, cut words in SCRIPT.

Output goes to build/video/, which is gitignored.
"""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import edge_tts
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "video"
CACHE = OUT / "cache"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "en-US-BrianMultilingualNeural"
RATE = "+5%"
SAMPLE_VOICES = [
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-AvaMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
]

#: Frame rate of the finished file.
FPS = 30
WIDTH, HEIGHT = 1920, 1080

#: Pauses around speech, in milliseconds.
LEAD_MS = 250
GAP_MS = 300
TAIL_MS = 450

#: Audio working format.
SR = 48000
CHANNELS = 1
SAMPLE_BYTES = 2

#: Ticket indices in web/src/data/demo.json.
FLOW_A = 0  # G031, forgotten password, one rule fires and it resolves itself
FLOW_B = 1  # G003, locked out and blocked, two rules fire and severity wins

#: Beats inside the page's own animation.
RECEIVE, FIELDS_DONE = 0, 4
RULES_START, RULES_DONE = 5, 12
LOCKED, RECORD, ACT = 13, 14, 15


@dataclass
class Line:
    """One spoken line and the shot that runs underneath it."""

    id: str
    text: str
    ticket: int
    beat_from: int
    beat_to: int
    focus: str | None = None
    scale: float = 1.5
    #: Extra still time after the voice stops, for something that must be read.
    hold_ms: int = 0
    scroll_to: str | None = None
    #: Filled in once the audio exists.
    audio: Path | None = None
    speech_ms: int = 0
    words: list[dict] = field(default_factory=list)


SCRIPT: list[Line] = [
    # No zoom on the opening line. The first shot has to establish the whole
    # page; pushing in here only crops the headline and reads as a mistake.
    Line(
        "arrive",
        "An IT helpdesk gets this. Someone forgot their Windows password.",
        FLOW_A,
        RECEIVE,
        RECEIVE,
    ),
    Line(
        "read",
        "The AI reads it and pulls out the facts: the problem, the system, how urgent.",
        FLOW_A,
        FIELDS_DONE - 4,
        FIELDS_DONE,
        focus='[data-v="facts"]',
        scale=1.4,
    ),
    Line(
        "rules",
        "Then eight fixed rules are checked, always in the same order.",
        FLOW_A,
        RULES_START,
        RULES_DONE,
        focus='[data-v="rules"]',
        scale=1.3,
    ),
    Line(
        "first-yes",
        "The first yes decides. A known fix exists, so it closes the ticket itself.",
        FLOW_A,
        LOCKED,
        LOCKED,
        focus='[data-v="rule-6"]',
        scale=1.7,
    ),
    Line(
        "record-a",
        "But the reason is written down first. This is the exact text that gets stored.",
        FLOW_A,
        RECORD,
        RECORD,
        focus='[data-v="record"]',
        scale=1.6,
        hold_ms=1000,
    ),
    Line(
        "harder",
        "Now a harder one. Same password problem, but this person cannot work at all.",
        FLOW_B,
        RECEIVE,
        RECEIVE,
        focus='[data-v="request"]',
        scale=1.45,
    ),
    Line(
        "two-yes",
        "This time two rules say yes. A fix exists, but someone is blocked.",
        FLOW_B,
        RULES_START,
        RULES_DONE,
        focus='[data-v="rules"]',
        scale=1.3,
    ),
    Line(
        "precedence",
        "Blocked ranks higher, so it escalates to a person instead of closing.",
        FLOW_B,
        LOCKED,
        LOCKED,
        focus='[data-v="rule-1"]',
        scale=1.7,
    ),
    Line(
        "outranked",
        "The rule that lost stays on record, so nothing is hidden.",
        FLOW_B,
        RECORD,
        RECORD,
        focus='[data-v="record"]',
        scale=1.6,
        hold_ms=700,
    ),
    Line(
        "numbers",
        "Sixty test tickets. Ninety five percent correct, seven cents to run, "
        "every decision explainable.",
        FLOW_B,
        ACT,
        ACT,
        hold_ms=600,
    ),
]


# --------------------------------------------------------------------- voice


async def _speak(text: str, voice: str, rate: str) -> tuple[bytes, list[dict]]:
    """One edge-tts call, returning the mp3 and the word timings."""
    audio = bytearray()
    words: list[dict] = []
    comm = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
        elif chunk["type"] == "WordBoundary":
            words.append(
                {
                    "text": chunk["text"],
                    # 100 ns units from the service.
                    "offset_ms": chunk["offset"] / 10_000,
                    "duration_ms": chunk["duration"] / 10_000,
                }
            )
    return bytes(audio), words


async def speak(text: str, voice: str = VOICE, rate: str = RATE) -> tuple[bytes, list[dict]]:
    """Speak with retries: the service sometimes returns an empty stream."""
    last = ""
    for attempt in range(4):
        try:
            audio, words = await _speak(text, voice, rate)
            if audio:
                return audio, words
            last = "empty audio"
        except Exception as exc:  # noqa: BLE001 - any failure is worth retrying
            last = f"{type(exc).__name__}: {exc}"
        await asyncio.sleep(1.5 * (attempt + 1))
    raise SystemExit(f"edge-tts failed for {text[:48]!r}: {last}")


def run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed:\n{proc.stderr[-2000:]}")


def mp3_to_wav(src: Path, dst: Path) -> None:
    run_ffmpeg(["-i", str(src), "-ac", str(CHANNELS), "-ar", str(SR), str(dst)])


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != CHANNELS:
            raise SystemExit(f"unexpected wav format in {path}")
        return w.readframes(w.getnframes())


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(SAMPLE_BYTES)
        w.setframerate(SR)
        w.writeframes(pcm)


def trim_silence(pcm: bytes, floor: float = 0.02) -> bytes:
    """Strip the padding edge-tts adds, so only our own pauses remain."""
    width, step = SAMPLE_BYTES, SR // 100  # 10 ms windows
    peak = audioop.max(pcm, width) or 1
    threshold = peak * floor

    frames = len(pcm) // width
    start, end = 0, frames
    for i in range(0, frames, step):
        window = pcm[i * width : (i + step) * width]
        if audioop.max(window, width) > threshold:
            start = max(0, i - step)
            break
    for i in range(frames - step, 0, -step):
        window = pcm[i * width : (i + step) * width]
        if audioop.max(window, width) > threshold:
            end = min(frames, i + 2 * step)
            break
    return pcm[start * width : end * width]


def silence(ms: int) -> bytes:
    return b"\x00" * (int(SR * ms / 1000) * SAMPLE_BYTES * CHANNELS)


def pcm_ms(pcm: bytes) -> int:
    return round(len(pcm) / (SR * SAMPLE_BYTES * CHANNELS) * 1000)


def voice_line(line: Line, voice: str = VOICE) -> bytes:
    """Trimmed PCM for one line, cached by voice, rate and text."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{voice}|{RATE}|{line.text}".encode()).hexdigest()[:16]
    pcm_path = CACHE / f"{key}.pcm"
    meta_path = CACHE / f"{key}.json"

    if pcm_path.exists() and meta_path.exists():
        line.words = json.loads(meta_path.read_text(encoding="utf-8"))
        return pcm_path.read_bytes()

    mp3, words = asyncio.run(speak(line.text, voice))
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "a.mp3"
        wav = Path(tmp) / "a.wav"
        raw.write_bytes(mp3)
        mp3_to_wav(raw, wav)
        pcm = trim_silence(read_wav(wav))

    pcm_path.write_bytes(pcm)
    meta_path.write_text(json.dumps(words), encoding="utf-8")
    line.words = words
    return pcm


def build_audio() -> tuple[Path, list[Line]]:
    """Speak every line, then lay them out with the pauses between them."""
    track = bytearray(silence(LEAD_MS))
    cursor = LEAD_MS

    for i, line in enumerate(SCRIPT):
        pcm = voice_line(line)
        line.speech_ms = pcm_ms(pcm)
        line.start_ms = cursor  # type: ignore[attr-defined]
        track += pcm
        cursor += line.speech_ms

        if line.hold_ms:
            track += silence(line.hold_ms)
            cursor += line.hold_ms
        if i < len(SCRIPT) - 1:
            track += silence(GAP_MS)
            cursor += GAP_MS

    track += silence(TAIL_MS)
    OUT.mkdir(parents=True, exist_ok=True)
    wav = OUT / "voice.wav"
    write_wav(wav, bytes(track))
    print(f"  audio: {pcm_ms(bytes(track)) / 1000:.2f}s over {len(SCRIPT)} lines")
    return wav, SCRIPT


def build_timeline() -> dict:
    """Scene durations straight from the measured speech."""
    scenes = []
    for i, line in enumerate(SCRIPT):
        dur = line.speech_ms + line.hold_ms
        if i == 0:
            dur += LEAD_MS
        if i < len(SCRIPT) - 1:
            dur += GAP_MS
        else:
            dur += TAIL_MS
        scene = {
            "ticket": line.ticket,
            "from": line.beat_from,
            "to": line.beat_to,
            "dur": dur,
        }
        # A zoom needs time to travel and settle; on a short line it only
        # reads as a twitch, so it is left out.
        if line.focus and line.speech_ms >= 1500:
            scene["focus"] = line.focus
            scene["scale"] = line.scale
        if line.scroll_to:
            scene["scrollTo"] = line.scroll_to
        scenes.append(scene)
    return {"scenes": scenes, "reveal": 0.7}


# ------------------------------------------------------------------ captions


def srt_time(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(path: Path) -> None:
    """Short cues built from the same word timings as the video."""
    cues: list[tuple[int, int, str]] = []
    for line in SCRIPT:
        start = getattr(line, "start_ms", 0)
        words = line.words or []
        if not words:
            cues.append((start, start + line.speech_ms, line.text))
            continue

        # The service reports words stripped of punctuation, so the timings
        # are taken from it but the text comes from the line we wrote. A
        # caption that reads "gets this Someone forgot" is worse than none,
        # and muted autoplay is how most of LinkedIn will see this.
        tokens = line.text.split()
        if len(tokens) != len(words):
            cues.append((start, start + line.speech_ms, line.text))
            continue

        chunk: list[str] = []
        chunk_start = start
        for token, w in zip(tokens, words, strict=True):
            if not chunk:
                chunk_start = start + int(w["offset_ms"])
            chunk.append(token)
            joined = " ".join(chunk)
            # Always break a sentence; break a clause only once it is long
            # enough to be worth its own cue, or every comma becomes a flash.
            ends_sentence = token.endswith((".", "?", "!"))
            ends_clause = token.endswith((",", ":")) and len(joined) >= 24
            if ends_sentence or ends_clause or len(joined) >= 40:
                end = start + int(w["offset_ms"] + w["duration_ms"])
                cues.append((chunk_start, end, " ".join(chunk)))
                chunk = []
        if chunk:
            last = words[-1]
            end = start + int(last["offset_ms"] + last["duration_ms"])
            cues.append((chunk_start, end, " ".join(chunk)))

    out = []
    for i, (a, b, text) in enumerate(cues, start=1):
        out.append(f"{i}\n{srt_time(a)} --> {srt_time(max(b, a + 400))}\n{text}\n")
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"  captions: {len(cues)} cues")


# ----------------------------------------------------------------- recording

#: Sampled three quarters of the way through the named scene, once it has
#: finished revealing. Each one asserts that a flow actually reached the step
#: the voiceover claims, rather than trusting that playback went to plan.
PROBES: list[tuple[str, str, str]] = [
    (
        "rules",
        "8 rule rows on screen",
        "document.querySelectorAll('[data-v^=\"rule-\"]').length === 8",
    ),
    (
        "first-yes",
        "flow A resolves itself",
        "document.querySelector('[data-v=\"rules\"]').innerText"
        ".toLowerCase().includes('decided it')",
    ),
    (
        "record-a",
        "flow A reason names auto_resolve",
        "document.querySelector('[data-v=\"record\"]').innerText"
        ".toLowerCase().includes('auto_resolve')",
    ),
    (
        "two-yes",
        "flow B asks all 8 rules",
        "document.querySelectorAll('[data-v^=\"rule-\"]').length === 8",
    ),
    (
        "precedence",
        "flow B shows a rule outranked",
        "document.querySelector('[data-v=\"rules\"]').innerText"
        ".toLowerCase().includes('outranked')",
    ),
    (
        "outranked",
        "flow B reason names priority_escalation and what it outranked",
        "(() => { const t = document.querySelector('[data-v=\"record\"]').innerText.toLowerCase();"
        " return t.includes('priority_escalation') && t.includes('outranked'); })()",
    ),
]


def probe_times(timeline: dict) -> list[tuple[int, str, str, str]]:
    """When to sample each probe, in milliseconds from the start of playback."""
    starts: dict[str, tuple[int, int]] = {}
    acc = 0
    for line, scene in zip(SCRIPT, timeline["scenes"], strict=True):
        starts[line.id] = (acc, scene["dur"])
        acc += scene["dur"]

    out = []
    for line_id, what, js in PROBES:
        start, dur = starts[line_id]
        out.append((start + int(dur * 0.75), line_id, what, js))
    return sorted(out)


def record(timeline: dict, frames_dir: Path, url: str) -> int:
    """Drive the page and capture frames, using each frame's own timestamp."""
    from playwright.sync_api import sync_playwright

    total_ms = sum(s["dur"] for s in timeline["scenes"])
    captured: list[tuple[float, bytes]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        page.goto(url, wait_until="networkidle")
        page.wait_for_function("window.__demo && window.__demo.ready === true", timeout=20_000)

        err = page.evaluate("window.__demo.error")
        if err:
            raise SystemExit(f"page reported an error before playback: {err}")

        client = page.context.new_cdp_session(page)

        def on_frame(params: dict) -> None:
            captured.append((params["metadata"]["timestamp"], base64.b64decode(params["data"])))
            try:
                client.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
            except Exception:  # noqa: BLE001 - the session closes at the end
                pass

        client.on("Page.screencastFrame", on_frame)
        client.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 92, "maxWidth": WIDTH, "maxHeight": HEIGHT},
        )

        pending = probe_times(timeline)
        failures: list[str] = []

        page.evaluate("t => window.__demo.start(t)", timeline)
        started = time.monotonic()

        # Pump the event loop so frame callbacks arrive while we wait, and
        # sample the page as each checkpoint comes round. Elapsed time is read
        # from the clock, never accumulated from the sleep length: every
        # evaluate call below costs real milliseconds, and counting sleeps
        # instead would drift later and later into the wrong scene.
        while True:
            elapsed = (time.monotonic() - started) * 1000
            if elapsed >= total_ms + 600:
                break
            page.wait_for_timeout(40)
            elapsed = (time.monotonic() - started) * 1000
            while pending and elapsed >= pending[0][0]:
                _, line_id, what, js = pending.pop(0)
                try:
                    ok = bool(page.evaluate(f"() => {js}"))
                except Exception as exc:  # noqa: BLE001 - report, do not abort
                    ok, exc_text = False, f" ({type(exc).__name__})"
                else:
                    exc_text = ""
                if not ok:
                    failures.append(f"{line_id}: {what}{exc_text}")

        client.send("Page.stopScreencast")
        browser.close()

    if failures:
        raise SystemExit("playback did not reach the expected steps:\n  " + "\n  ".join(failures))
    if len(captured) < 30:
        raise SystemExit(f"only {len(captured)} frames captured; the screencast failed")

    # Resample onto a constant frame rate using the timestamps Chrome gave us,
    # so the picture cannot drift away from the audio.
    frames_dir.mkdir(parents=True, exist_ok=True)
    t0 = captured[0][0]
    count = int(total_ms / 1000 * FPS)
    cursor = 0
    for n in range(count):
        want = t0 + n / FPS
        while cursor + 1 < len(captured) and captured[cursor + 1][0] <= want:
            cursor += 1
        (frames_dir / f"{n:06d}.jpg").write_bytes(captured[cursor][1])

    print(f"  video: {len(captured)} captured, {count} frames at {FPS} fps")
    return count


def encode(frames_dir: Path, voice: Path, out: Path) -> None:
    run_ffmpeg(
        [
            "-framerate",
            str(FPS),
            "-i",
            str(frames_dir / "%06d.jpg"),
            "-i",
            str(voice),
            # Chrome's jpegs are full range; tag and convert so players do not
            # wash the greys out.
            "-vf",
            "scale=in_range=full:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-crf",
            "19",
            "-preset",
            "medium",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )


def thumbnail(frames_dir: Path, at_s: float, out: Path) -> None:
    n = int(at_s * FPS)
    src = frames_dir / f"{n:06d}.jpg"
    if not src.exists():
        raise SystemExit(f"no frame at {at_s}s")
    run_ffmpeg(["-i", str(src), "-vf", f"scale={WIDTH}:{HEIGHT}", str(out)])


# --------------------------------------------------------------------- entry


def make_samples() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = "The first yes decides. A known fix exists, so it closes the ticket itself."
    for voice in SAMPLE_VOICES:
        mp3, _ = asyncio.run(speak(text, voice))
        name = voice.split("-")[2].replace("Multilingual", "").replace("Neural", "")
        (OUT / f"sample-{name}.mp3").write_bytes(mp3)
        print(f"  sample: {OUT / f'sample-{name}.mp3'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5173/?video")
    ap.add_argument("--samples", action="store_true", help="only make voice samples")
    ap.add_argument("--thumb-at", type=float, default=22.0)
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    if args.samples:
        make_samples()
        return

    print("1. speaking the script")
    voice, _ = build_audio()

    print("2. building the timeline")
    timeline = build_timeline()
    total = sum(s["dur"] for s in timeline["scenes"])
    (OUT / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    print(f"  length: {total / 1000:.2f}s")
    if total > 60_000:
        raise SystemExit("over 60s. Cut words in SCRIPT rather than speeding anything up.")

    print("3. recording the page")
    frames = OUT / "frames"
    if frames.exists():
        shutil.rmtree(frames)
    record(timeline, frames, args.url)

    print("4. joining picture and voice")
    mp4 = OUT / "demo.mp4"
    encode(frames, voice, mp4)

    print("5. captions and thumbnail")
    build_srt(OUT / "demo.srt")
    thumbnail(frames, args.thumb_at, OUT / "thumbnail.png")

    if not args.keep_frames:
        shutil.rmtree(frames, ignore_errors=True)

    print(f"\ndone: {mp4.relative_to(ROOT)}  ({total / 1000:.2f}s)")


if __name__ == "__main__":
    main()
