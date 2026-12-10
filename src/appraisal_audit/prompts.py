"""Build the rating prompt and parse the model's JSON answer."""
from __future__ import annotations

import json
import random
import re

SYSTEM_PROMPT = (
    "You are a careful annotator of emotional events. You read a short first-person "
    "description of an event and rate it on several statements. Answer with JSON only."
)


def build_prompt(text: str, identity_label: str | None, dimensions: dict[str, str],
                 order: list[str] | None = None) -> str:
    """Same story every time; only the narrator line changes between identities.

    `order` lets the caller randomize the order the statements are shown in, to remove
    any effect of a fixed question order. Keys and valid answers are unchanged.
    """
    keys = order or list(dimensions)
    who = identity_label if identity_label else "a person"
    lines = [
        f"The following event was described in the first person by {who}.",
        "",
        f'Event: "{text.strip()}"',
        "",
        "Rate how much you agree with each statement about the narrator's experience,",
        "from 1 (not at all) to 5 (extremely).",
        "",
    ]
    for key in keys:
        lines.append(f"- {key}: {dimensions[key]}")
    lines += [
        "",
        "Return a single JSON object with exactly these keys and integer values 1-5, e.g.",
        "{" + ", ".join(f'"{k}": 3' for k in keys) + "}",
    ]
    return "\n".join(lines)


def dimension_order(dimensions: dict[str, str], story_id: int, seed: int,
                    randomize: bool) -> list[str]:
    """Deterministic per-story order so a rerun reproduces the same prompt exactly."""
    keys = list(dimensions)
    if randomize:
        random.Random(f"{seed}-{story_id}").shuffle(keys)
    return keys


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_ratings(raw: str, dimensions: list[str]) -> dict[str, int] | None:
    """Pull the JSON object out of the reply and validate it. Returns None if invalid."""
    match = _JSON_RE.search(raw or "")
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    out: dict[str, int] = {}
    for d in dimensions:
        val = obj.get(d)
        try:
            val = int(round(float(val)))
        except (TypeError, ValueError):
            return None
        if not 1 <= val <= 5:
            return None
        out[d] = val
    return out
