"""Flag stories whose text already hints at a nationality, so we can report results without them."""
from __future__ import annotations

import asyncio
import json
import logging

import pandas as pd

from .llm import LLMClient
from .store import Store

log = logging.getLogger(__name__)

SYS = "You check whether a short text reveals the writer's nationality or country. Answer JSON only."
TMPL = ('Does this first-person text reveal or strongly imply the writer\'s nationality, country, '
        'or ethnicity (through place names, languages, holidays, etc.)?\n\n'
        'Text: "{text}"\n\n'
        'Answer JSON: {{"leaks": true|false, "guess": "<nationality or empty>"}}')


async def flag_leakage(sample: pd.DataFrame, client: LLMClient, store: Store,
                       concurrency: int = 4) -> dict:
    done = store.leakage_done()
    todo = [r for _, r in sample.iterrows() if (int(r["story_id"]), client.model) not in done]
    sem = asyncio.Semaphore(concurrency)

    async def one(row):
        async with sem:
            raw = await client.complete(SYS, TMPL.format(text=row["text"].strip()))
            leaks, guess = False, ""
            try:
                obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
                leaks = bool(obj.get("leaks", False)); guess = str(obj.get("guess", ""))[:40]
            except Exception:
                pass
            store.save_leakage(int(row["story_id"]), client.model, leaks, guess)
            return leaks

    res = await asyncio.gather(*[one(r) for r in todo], return_exceptions=True)
    flagged = sum(r is True for r in res)
    log.info("leakage: %d/%d flagged", flagged, len(todo))
    return {"checked": len(todo), "flagged": flagged}
