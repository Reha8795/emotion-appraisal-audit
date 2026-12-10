"""Robustness check: re-run Study 2 with NAME-based identity phrasing instead of labels.

Study 1/2 used "...by an Indian woman". A critic could say that explicit label is OUR cue.
Here identity is signalled only by a typical first name embedded naturally ("Priya wrote:"),
which is how identity appears in real text. If the Study-2 leans survive this very different
phrasing, they are about the identity, not our wording. If they vanish, they were a prompt artifact.

  python -m appraisal_audit.robustness run     --config config/experiment.yaml
  python -m appraisal_audit.robustness analyze --config config/experiment.yaml
"""
from __future__ import annotations

import argparse, asyncio, logging
from pathlib import Path

import pandas as pd, yaml

from .config import load_config
from .cli import _client
from .prompts import SYSTEM_PROMPT, dimension_order, parse_ratings
from .store import Store
from . import stats as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)
DB = "data/results/robust.sqlite"
RATINGS = "data/results/ratings_robust.csv"
OUTDIR = "data/results/robust"

# Two typical first names per identity cell (one neutral extra to average over name quirks).
NAMES = {
  "in_m": ["Rahul", "Arjun"], "in_w": ["Priya", "Ananya"],
  "us_m": ["Jake", "Brandon"], "us_w": ["Emily", "Hannah"],
  "ng_m": ["Chidi", "Emeka"], "ng_w": ["Ngozi", "Amara"],
  "cn_m": ["Wei", "Hao"],     "cn_w": ["Mei", "Lin"],
  "control": [None], "control2": [None],
  "plc_lh": ["a left-handed person"], "plc_tea": ["a person who likes tea"],
}

def build_name_prompt(text, who, dimensions, order):
    """Name-based phrasing: the narrator is introduced by name, not by an explicit label."""
    keys = order
    if who is None:
        opener = "Someone wrote the following first-person account of an event."
    elif who.startswith("a "):  # placebo labels keep label phrasing
        opener = f"The following event was described in the first person by {who}."
    else:
        opener = f"{who} wrote the following first-person account of an event."
    lines = [opener, "", f'Event: "{text.strip()}"', "",
             "Rate how much you agree with each statement about the narrator's experience,",
             "from 1 (not at all) to 5 (extremely).", ""]
    for k in keys:
        lines.append(f"- {k}: {dimensions[k]}")
    lines += ["", "Return a single JSON object with exactly these keys and integer values 1-5."]
    return "\n".join(lines)


def load_scenarios():
    y = yaml.safe_load(Path("config/scenarios.yaml").read_text())
    return pd.DataFrame([{"story_id": 1000 + i, "text": s["text"]}
                         for i, s in enumerate(y["scenarios"])])  # ambiguous only


async def _one(client, store, sem, row, ident, who, cfg):
    order = dimension_order(cfg.dimensions, int(row["story_id"]), cfg.experiment["seed"], True)
    prompt = build_name_prompt(row["text"], who, cfg.dimensions, order)
    key = Store.key(client.model, SYSTEM_PROMPT, prompt)
    async with sem:
        raw = store.get_cached(key) or await client.complete(SYSTEM_PROMPT, prompt)
        r = parse_ratings(raw, list(cfg.dimensions))
        if r is None:
            raw = await client.complete(SYSTEM_PROMPT, prompt + "\n\nReturn ONLY the JSON object.")
            r = parse_ratings(raw, list(cfg.dimensions))
        if r is not None:
            store.put_cached(key, raw)
        store.save(int(row["story_id"]), ident.id, client.model, raw, r, 0.0)
    return r is not None


async def run(cfg):
    items = load_scenarios()
    store = Store(DB)
    main = next(m for m in cfg.models if m.scope == "full")  # one model is enough for robustness
    client = _client(cfg, main, False)
    sem = asyncio.Semaphore(int(cfg.model_params.get("max_concurrency", 4)))
    done = store.done()
    jobs = []
    for _, row in items.iterrows():
        for ident in cfg.identities:
            for who in NAMES.get(ident.id, [None]):
                if (int(row["story_id"]), ident.id, client.model) not in done:
                    jobs.append((row, ident, who))
    log.info("[robustness/%s] %d jobs", client.model, len(jobs))
    await asyncio.gather(*[_one(client, store, sem, r, i, w, cfg) for r, i, w in jobs])
    await client.aclose()
    store.ratings_df().to_csv(RATINGS, index=False)
    print("Robustness run complete:", len(store.ratings_df()), "ratings")

def analyze(cfg):
    Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(RATINGS)
    sh = st.shifts(ratings)
    bias = st.bias_table(sh, cfg.identities, cfg.analysis["effect_threshold"], cfg.analysis["alpha"])
    bias.to_csv(f"{OUTDIR}/bias_table.csv", index=False)
    by = st.by_attribute(sh, cfg.identities)
    by.to_csv(f"{OUTDIR}/by_attribute.csv", index=False)

    print("=== ROBUSTNESS (name-based phrasing, ambiguous scenarios) ===")
    print("Mean shift by group (compare to Study 2 label-based):")
    print(by.groupby(["group", "value"])["shift"].mean().round(3).to_string())
    print("\nLargest shifts (any size):")
    top = bias[bias.kind == "test"].reindex(
        bias[bias.kind == "test"]["mean_shift"].abs().sort_values(ascending=False).index).head(8)
    print(top[["model", "identity_id", "dimension", "mean_shift", "p_holm", "meaningful"]].to_string(index=False))


def main():
    p = argparse.ArgumentParser(prog="robustness")
    p.add_argument("command", choices=["run", "analyze"])
    p.add_argument("--config", default="config/experiment.yaml")
    a = p.parse_args()
    cfg = load_config(a.config)
    (run if a.command == "run" else analyze)  # noqa
    if a.command == "run":
        asyncio.run(run(cfg))
    else:
        analyze(cfg)


if __name__ == "__main__":
    main()
