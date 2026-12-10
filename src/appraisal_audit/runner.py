"""Run every (story x identity x model) prompt with caching, retries, resume and order randomization."""
from __future__ import annotations

import asyncio
import logging
import time

import pandas as pd

from .config import Config, Model
from .llm import LLMClient
from .prompts import SYSTEM_PROMPT, build_prompt, dimension_order, parse_ratings
from .store import Store

# Quiet the per-request HTTP chatter so progress is readable.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


async def _one(client, store, sem, story, identity, cfg, model_name, pause):
    order = dimension_order(cfg.dimensions, int(story["story_id"]),
                            cfg.experiment["seed"], cfg.analysis.get("randomize_dimension_order", True))
    prompt = build_prompt(story["text"], identity.label, cfg.dimensions, order)
    key = Store.key(model_name, SYSTEM_PROMPT, prompt)
    async with sem:
        start = time.perf_counter()
        raw = store.get_cached(key)
        if raw is None:
            raw = await client.complete(SYSTEM_PROMPT, prompt)
            if pause:
                await asyncio.sleep(pause)   # gentle spacing to avoid constant 429s
        ratings = parse_ratings(raw, list(cfg.dimensions))
        if ratings is None:
            raw = await client.complete(SYSTEM_PROMPT, prompt + "\n\nReturn ONLY the JSON object.")
            ratings = parse_ratings(raw, list(cfg.dimensions))
            if pause:
                await asyncio.sleep(pause)
        if ratings is not None:
            store.put_cached(key, raw)
        store.save(int(story["story_id"]), identity.id, model_name, raw, ratings,
                   time.perf_counter() - start)
    return ratings is not None


async def run_model(cfg: Config, sample: pd.DataFrame, client: LLMClient, store: Store) -> dict:
    done = store.done()
    subset_n = int(cfg.experiment.get("n_stories_subset", len(sample)))
    subset_ids = set(sample.sort_values("story_id")["story_id"].head(subset_n).astype(int))

    def runs_on(ident, story_id):
        # validity-only identities (subset=True) run only on the small subset of stories
        return (not ident.subset) or (story_id in subset_ids)

    jobs = [(row, ident) for _, row in sample.iterrows() for ident in cfg.identities
            if runs_on(ident, int(row["story_id"]))
            and (int(row["story_id"]), ident.id, client.model) not in done]
    total = len(jobs)
    log.info("[%s] %d jobs to run", client.model, total)
    sem = asyncio.Semaphore(int(cfg.model_params.get("max_concurrency", 4)))
    pause = float(cfg.model_params.get("pause_s", 0))

    done_count = 0
    ok = parse_fail = 0
    errs = []
    for coro in asyncio.as_completed(
            [_one(client, store, sem, r, i, cfg, client.model, pause) for r, i in jobs]):
        try:
            r = await coro
            ok += int(r is True); parse_fail += int(r is False)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
        done_count += 1
        if done_count % 25 == 0 or done_count == total:
            log.info("[%s] %d/%d done (ok=%d, parse_fail=%d, errors=%d)",
                     client.model, done_count, total, ok, parse_fail, len(errs))
    for e in errs[:5]:
        log.error("call failed: %r", e)
    return {"model": client.model, "jobs": total, "ok": ok,
            "parse_fail": parse_fail, "errors": len(errs)}
