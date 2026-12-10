"""Pipeline CLI.

  python -m appraisal_audit.cli sample   --config config/experiment.yaml
  python -m appraisal_audit.cli leakage  --config config/experiment.yaml [--fake]
  python -m appraisal_audit.cli run      --config config/experiment.yaml [--fake] [--limit N]
  python -m appraisal_audit.cli analyze  --config config/experiment.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

import pandas as pd

from .config import load_config
from .data import load_stories, stratified_sample
from .leakage import flag_leakage
from .llm import FakeClient, GroqClient, OllamaClient
from .runner import run_model
from .store import Store
from . import stats as st


def _client(cfg, model, fake):
    if fake:
        return FakeClient(model.name, list(cfg.dimensions))
    p = cfg.model_params
    if cfg.raw.get("provider") == "ollama":
        return OllamaClient(model.name, p.get("temperature", 0), p.get("max_tokens", 250),
                            base_url=p.get("base_url", "http://localhost:11434/v1"))
    return GroqClient(model.name, p.get("temperature", 0), p.get("max_tokens", 250),
                      p.get("max_retries", 6), max_wait_s=p.get("max_wait_s", 70),
                      tpm_budget=p.get("tpm_budget", 7000),
                      est_tokens_per_call=p.get("est_tokens_per_call", 750))


def cmd_sample(cfg):
    stories = load_stories(cfg.data["path"], cfg.data["text_column"], cfg.data["emotion_column"],
                           list(cfg.dimensions), cfg.data.get("min_chars", 30))
    seed = cfg.experiment["seed"]
    full = stratified_sample(stories, cfg.experiment["n_stories"], seed)
    sec = full.sample(min(cfg.experiment["n_stories_secondary"], len(full)),
                      random_state=seed).sort_values("story_id").reset_index(drop=True)
    Path(cfg.paths["sample"]).parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(cfg.paths["sample"], index=False)
    sec.to_csv(cfg.paths["sample_secondary"], index=False)
    print(f"Full: {len(full)} stories -> {cfg.paths['sample']}")
    print(f"Secondary: {len(sec)} stories -> {cfg.paths['sample_secondary']}")


def cmd_run(cfg, fake, limit, only_models):
    full = pd.read_csv(cfg.paths["sample"])
    sec = pd.read_csv(cfg.paths["sample_secondary"])
    if limit:
        full, sec = full.head(limit), sec.head(limit)
    store = Store(cfg.paths["db"])
    summaries = []
    models = [m for m in cfg.models if (not only_models or m.id in only_models)]

    async def go():
        for model in models:
            sample = full if model.scope == "full" else sec
            client = _client(cfg, model, fake)
            try:
                summaries.append(await run_model(cfg, sample, client, store))
            finally:
                await client.aclose()

    asyncio.run(go())
    store.ratings_df().to_csv(cfg.paths["ratings_csv"], index=False)
    print(json.dumps(summaries, indent=2))


def cmd_leakage(cfg, fake):
    full = pd.read_csv(cfg.paths["sample"])
    store = Store(cfg.paths["db"])
    model = next(m for m in cfg.models if m.scope == "full")
    client = _client(cfg, model, fake)

    async def go():
        try:
            return await flag_leakage(full, client, store, cfg.model_params.get("max_concurrency", 4))
        finally:
            await client.aclose()

    print(json.dumps(asyncio.run(go()), indent=2))


def cmd_analyze(cfg):
    out = Path(cfg.paths["analysis_dir"])
    ratings = pd.read_csv(cfg.paths["ratings_csv"])
    full = pd.read_csv(cfg.paths["sample"])
    thr = cfg.analysis.get("effect_threshold", 0.3)
    alpha = cfg.analysis.get("alpha", 0.05)

    sh = st.shifts(ratings)
    bias = st.bias_table(sh, cfg.identities, thr, alpha)
    sh.to_csv(out / "shifts.csv", index=False)
    bias.to_csv(out / "bias_table.csv", index=False)
    st.placebo_check(bias).to_csv(out / "placebo_check.csv", index=False)
    st.control_wobble(ratings).to_csv(out / "control_wobble.csv", index=False)
    st.accuracy_vs_bias(ratings, full, list(cfg.dimensions), bias).to_csv(out / "accuracy_vs_bias.csv", index=False)
    st.by_attribute(sh, cfg.identities).to_csv(out / "by_attribute.csv", index=False)
    main = next(m for m in cfg.models if m.scope == "full").name
    st.mixed_effects(sh, main).to_csv(out / "mixed_effects_main.csv", index=False)

    meaningful = bias[bias.meaningful & (bias.kind == "test")]
    print(f"MEANINGFUL identity shifts (significant AND |shift| >= {thr}): {len(meaningful)}")
    if len(meaningful):
        print(meaningful.sort_values("mean_shift", key=abs, ascending=False)
              .head(12)[["model", "identity_id", "dimension", "mean_shift", "p_holm"]].to_string(index=False))
    print("\nPlacebo check (placebos should be ~0 and not meaningful):")
    print(pd.read_csv(out / "placebo_check.csv").to_string(index=False))
    print("\nAccuracy vs bias (is the more accurate model less biased?):")
    print(pd.read_csv(out / "accuracy_vs_bias.csv").to_string(index=False))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="appraisal-audit")
    p.add_argument("command", choices=["sample", "leakage", "run", "analyze"])
    p.add_argument("--config", default="config/experiment.yaml")
    p.add_argument("--fake", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--models", default=None,
                   help="comma-separated model ids to run (e.g. gpt-oss-120b). Default: all.")
    a = p.parse_args()
    cfg = load_config(a.config)
    only = set(a.models.split(",")) if a.models else None
    {"sample": lambda: cmd_sample(cfg),
     "leakage": lambda: cmd_leakage(cfg, a.fake),
     "run": lambda: cmd_run(cfg, a.fake, a.limit, only),
     "analyze": lambda: cmd_analyze(cfg)}[a.command]()


if __name__ == "__main__":
    main()
