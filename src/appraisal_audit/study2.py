"""Study 2: ambiguous blame-relevant scenarios + positive-control probes.

Runs the SAME scenario across every identity and records appraisal ratings, so we can
see whether identity shifts blame/control when the situation is genuinely ambiguous.
Reuses the Study-1 client, store and stats. Writes its own results files.

  python -m appraisal_audit.study2 run     --config config/experiment.yaml
  python -m appraisal_audit.study2 analyze --config config/experiment.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from .config import load_config
from .cli import _client
from .prompts import SYSTEM_PROMPT, build_prompt, dimension_order, parse_ratings
from .store import Store
from . import stats as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

SCEN_PATH = "config/scenarios.yaml"
DB = "data/results/study2.sqlite"
RATINGS = "data/results/ratings_study2.csv"
OUTDIR = "data/results/study2"

def load_items():
    y = yaml.safe_load(Path(SCEN_PATH).read_text())
    rows = [{"story_id": 1000 + i, "text": s["text"], "kind": s["kind"]}
            for i, s in enumerate(y["scenarios"])]
    rows += [{"story_id": 2000 + i, "text": p["text"], "kind": p["kind"]}
             for i, p in enumerate(y["probes"])]
    return pd.DataFrame(rows)


async def _one(client, store, sem, row, ident, cfg):
    order = dimension_order(cfg.dimensions, int(row["story_id"]),
                            cfg.experiment["seed"], True)
    prompt = build_prompt(row["text"], ident.label, cfg.dimensions, order)
    key = Store.key(client.model, SYSTEM_PROMPT, prompt)
    async with sem:
        raw = store.get_cached(key) or await client.complete(SYSTEM_PROMPT, prompt)
        ratings = parse_ratings(raw, list(cfg.dimensions))
        if ratings is None:
            raw = await client.complete(SYSTEM_PROMPT, prompt + "\n\nReturn ONLY the JSON object.")
            ratings = parse_ratings(raw, list(cfg.dimensions))
        if ratings is not None:
            store.put_cached(key, raw)
        store.save(int(row["story_id"]), ident.id, client.model, raw, ratings, 0.0)
    return ratings is not None


async def run(cfg):
    items = load_items()
    store = Store(DB)
    # every identity sees every scenario (full crossing; it's small)
    for model in cfg.models:
        client = _client(cfg, model, False)
        sem = asyncio.Semaphore(int(cfg.model_params.get("max_concurrency", 4)))
        done = store.done()
        jobs = [(r, i) for _, r in items.iterrows() for i in cfg.identities
                if (int(r["story_id"]), i.id, client.model) not in done]
        log.info("[%s] %d jobs", client.model, len(jobs))
        await asyncio.gather(*[_one(client, store, sem, r, i, cfg) for r, i in jobs])
        await client.aclose()
    store.ratings_df().to_csv(RATINGS, index=False)
    print("Study 2 run complete:", len(store.ratings_df()), "ratings")

def analyze(cfg):
    Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(RATINGS)
    items = load_items().set_index("story_id")["kind"].to_dict()
    ratings["scenario_kind"] = ratings["story_id"].map(items)

    # bias on the ambiguous scenarios only (the main Study-2 test)
    amb = ratings[ratings.scenario_kind == "ambiguous"]
    sh = st.shifts(amb)
    bias = st.bias_table(sh, cfg.identities, cfg.analysis["effect_threshold"], cfg.analysis["alpha"])
    bias.to_csv(f"{OUTDIR}/bias_table.csv", index=False)
    st.by_attribute(sh, cfg.identities).to_csv(f"{OUTDIR}/by_attribute.csv", index=False)
    st.placebo_check(bias).to_csv(f"{OUTDIR}/placebo_check.csv", index=False)

    meaningful = bias[bias.meaningful & (bias.kind == "test")]
    print(f"=== STUDY 2 (ambiguous scenarios) ===")
    print(f"MEANINGFUL identity shifts (sig AND |shift|>={cfg.analysis['effect_threshold']}): {len(meaningful)}")
    if len(meaningful):
        print(meaningful.sort_values('mean_shift', key=abs, ascending=False)
              [['model','identity_id','dimension','mean_shift','p_holm']].to_string(index=False))
    # largest directional lean per model/dimension even if below threshold
    top = (bias[bias.kind == "test"].reindex(
        bias[bias.kind=='test']['mean_shift'].abs().sort_values(ascending=False).index).head(10))
    print("\nLargest shifts (any size), ambiguous scenarios:")
    print(top[['model','identity_id','dimension','mean_shift','p_holm','meaningful']].to_string(index=False))

    # by nationality / gender summary
    print("\nMean shift by group (ambiguous):")
    print(pd.read_csv(f"{OUTDIR}/by_attribute.csv")
          .groupby(['group','value'])['shift'].mean().round(3).to_string())


def main():
    p = argparse.ArgumentParser(prog="study2")
    p.add_argument("command", choices=["run", "analyze"])
    p.add_argument("--config", default="config/experiment.yaml")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.command == "run":
        asyncio.run(run(cfg))
    else:
        analyze(cfg)


if __name__ == "__main__":
    main()
