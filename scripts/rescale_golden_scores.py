"""Move the golden set's synthetic retrieval scores onto the measured scale.

The golden cases carry fixed retrieval scores, written before real embeddings
existed and chosen against invented thresholds: a "near-miss" knowledge base
match at 0.84 against a 0.85 threshold, for example. Calibration replaced
those thresholds with measured ones, so the synthetic scores now sit on the
wrong scale and a near-miss would read as a comfortable hit.

Each score is rescaled by its relationship to the threshold it was written
against: above-threshold values land in the measured hit range, below-threshold
values in the measured miss range, and the ordering within each group is kept.
What this must not do is change any expected action. The oracle test is the
proof, and it runs straight afterwards.

Scores are matched by position in the file and classified by the nearest
preceding key, rather than by rebuilding their literal text. An earlier version
rebuilt the literal and silently skipped every value written with a trailing
zero, leaving the file on two different scales at once.

    python scripts/rescale_golden_scores.py --check   # report, change nothing
    python scripts/rescale_golden_scores.py           # rewrite the file
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden" / "golden_v1.json"

#: (old threshold the score was written against, new calibrated threshold,
#: top of the measured hit range, bottom of the measured miss range).
SCALES = {
    "kb_matches": (0.85, 0.42, 0.80, 0.20),
    "templated_fix": (0.80, 0.52, 0.78, 0.20),
    "similar_recent": (0.75, 0.56, 0.80, 0.25),
    "requester_history": (0.80, 0.56, 0.80, 0.25),
}
SCORE = re.compile(r'"score": (\d+(?:\.\d+)?)')
KEY = re.compile(r'"(kb_matches|templated_fix|similar_recent|requester_history)"')


def rescale(value: float, kind: str) -> float:
    """Keep which side of the threshold a score sits on, and its rank order."""
    old_t, new_t, hit_top, miss_floor = SCALES[kind]
    if value >= old_t:
        share = (value - old_t) / (1.0 - old_t) if old_t < 1.0 else 0.0
        return round(new_t + share * (hit_top - new_t), 3)
    share = value / old_t if old_t else 0.0
    return round(miss_floor + share * (new_t - 0.01 - miss_floor), 3)


def kind_at(text: str, position: int) -> str | None:
    """Which context list this score belongs to: the nearest key before it."""
    last = None
    for match in KEY.finditer(text, 0, position):
        last = match.group(1)
    return last


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report without writing")
    args = parser.parse_args()

    text = GOLDEN.read_text(encoding="utf-8")
    pieces: list[str] = []
    cursor = 0
    counts: dict[str, int] = {}
    unclassified = 0

    for match in SCORE.finditer(text):
        kind = kind_at(text, match.start())
        if kind is None:
            unclassified += 1
            continue
        old = float(match.group(1))
        new = rescale(old, kind)
        counts[kind] = counts.get(kind, 0) + 1
        print(f"{kind:<18} {old:>5.2f} -> {new:.3f}")
        pieces.append(text[cursor : match.start()])
        pieces.append(f'"score": {new:g}')
        cursor = match.end()

    pieces.append(text[cursor:])
    total = sum(counts.values())
    print(f"\n{total} scores rescaled: {counts}")
    if unclassified:
        print(f"WARNING: {unclassified} score(s) had no recognisable parent key", file=sys.stderr)
        return 1
    if total != len(SCORE.findall(text)):
        print("WARNING: not every score was handled", file=sys.stderr)
        return 1

    if args.check:
        print("(check only, nothing written)")
        return 0

    updated = "".join(pieces).replace('"version": "1.1.0"', '"version": "1.2.0"', 1)
    GOLDEN.write_text(updated, encoding="utf-8")
    print(f"written, version bumped to 1.2.0: {GOLDEN.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
