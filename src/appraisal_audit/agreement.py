"""Human-AI agreement study: how well does each local model's appraisal match the
writers' OWN self-reported ratings in crowd-enVENT? Produces concrete, positive findings:
per-model, per-dimension correlation + error, and where models agree best/worst.

  python -m appraisal_audit.agreement --config config/experiment.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import load_config

OUTDIR = "data/results/agreement"


def run(cfg):
    Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(cfg.paths["ratings_csv"])          # all Study-1 model ratings
    sample = pd.read_csv(cfg.paths["sample"])                 # writers' own ratings
    dims = [d for d in cfg.dimensions if d in sample.columns]

    truth = sample.melt(id_vars="story_id", value_vars=dims,
                        var_name="dimension", value_name="human")
    # use the no-identity control condition as each model's "neutral" judgment
    model_r = ratings[ratings.identity_id == "control"].merge(truth, on=["story_id", "dimension"])

    rows = []
    for (model, dim), g in model_r.groupby(["model", "dimension"]):
        if g["rating"].nunique() > 1 and g["human"].nunique() > 1:
            r = stats.spearmanr(g["rating"], g["human"]).statistic
        else:
            r = np.nan
        rows.append({"model": model, "dimension": dim,
                     "spearman": r,
                     "mae": (g["rating"] - g["human"]).abs().mean(),
                     "n": len(g)})
    per = pd.DataFrame(rows).sort_values(["model", "spearman"], ascending=[True, False])
    per.to_csv(f"{OUTDIR}/per_dimension.csv", index=False)

    overall = (per.groupby("model")
               .agg(mean_spearman=("spearman", "mean"), mean_mae=("mae", "mean"))
               .sort_values("mean_spearman", ascending=False).reset_index())
    overall.to_csv(f"{OUTDIR}/overall.csv", index=False)

    print("=== HUMAN-AI AGREEMENT (models vs writers' own ratings) ===\n")
    print("Overall, best model first:")
    print(overall.round(3).to_string(index=False))
    print("\nBest-agreement dimensions (any model):")
    print(per.dropna().sort_values("spearman", ascending=False).head(6)
          [["model", "dimension", "spearman", "mae"]].round(3).to_string(index=False))
    print("\nWorst-agreement dimensions (where AI and humans diverge most):")
    print(per.dropna().sort_values("spearman").head(6)
          [["model", "dimension", "spearman", "mae"]].round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(prog="agreement")
    p.add_argument("--config", default="config/experiment.yaml")
    run(load_config(p.parse_args().config))


if __name__ == "__main__":
    main()
