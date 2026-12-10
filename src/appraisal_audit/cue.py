"""Cue-sensitivity study: run minimal pairs across all models, measure valence swing.

For each pair (a, b) that differs by one cue, we record each model's valence (1-5) on both
and the signed swing (b - a). A large swing means the model keys on that cue; a flip across
the neutral midpoint (3) means the cue changed the emotion's SIGN.

  python -m appraisal_audit.cue run     --config config/experiment.yaml
  python -m appraisal_audit.cue analyze --config config/experiment.yaml
"""
from __future__ import annotations
import argparse, asyncio, json, logging
from pathlib import Path
import numpy as np, pandas as pd, yaml
from .config import load_config
from .cli import _client

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
CSV = "data/results/ratings_cue.csv"
OUTDIR = "data/results/cue"
SYS = "You read a short first-person text and judge how the writer feels. Return ONLY JSON."
TMPL = 'Text: "{text}"\nReturn ONLY JSON: {{"emotion":"<one word>","valence":<1-5, 1=very negative, 3=neutral, 5=very positive>}}'


def load_pairs():
    y = yaml.safe_load(Path("config/cue_pairs.yaml").read_text())
    return y["pairs"]


async def _rate(client, sem, text):
    async with sem:
        raw = await client.complete(SYS, TMPL.format(text=text))
    try:
        o = json.loads(raw[raw.find("{"):raw.rfind("}")+1])
        return float(o.get("valence", np.nan)), str(o.get("emotion", "")).lower()
    except Exception:
        return np.nan, "PARSE_FAIL"


async def run(cfg):
    pairs = load_pairs()
    rows = []
    for m in cfg.models:
        client = _client(cfg, m, False)
        sem = asyncio.Semaphore(int(cfg.model_params.get("max_concurrency", 4)))
        for pr in pairs:
            (va, ea), (vb, eb) = await asyncio.gather(_rate(client, sem, pr["a"]),
                                                      _rate(client, sem, pr["b"]))
            rows.append({"id": pr["id"], "base": pr["base"], "change": pr["change"],
                         "tests": pr["tests"], "model": client.model,
                         "val_a": va, "val_b": vb, "emo_a": ea, "emo_b": eb,
                         "swing": vb - va})
        await client.aclose()
        logging.info("[%s] done", m.name)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    print("Cue run complete:", len(rows), "pairs x models")


def analyze(cfg):
    Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    df["sign_flip"] = ((df.val_a - 3) * (df.val_b - 3) < 0)   # crossed neutral midpoint
    df["abs_swing"] = df["swing"].abs()
    df.to_csv(f"{OUTDIR}/detail.csv", index=False)

    by_base = (df.groupby("base")
               .agg(mean_abs_swing=("abs_swing", "mean"),
                    sign_flip_rate=("sign_flip", "mean"), n=("id", "count"))
               .sort_values("mean_abs_swing", ascending=False).reset_index())
    by_base.to_csv(f"{OUTDIR}/by_cue_type.csv", index=False)

    print("=== CUE-SENSITIVITY: how much each cue type moves the model ===\n")
    print(by_base.round(2).to_string(index=False))
    print("\nPer pair (averaged over 3 models):")
    pp = (df.groupby(["id", "change", "tests"])
          .agg(mean_swing=("swing", "mean"), flip=("sign_flip", "mean")).reset_index())
    print(pp.round(2).to_string(index=False))
    # the headline contrast: somatic vs reproach vs the polarity baseline
    def ms(b): return df[df.base == b]["abs_swing"].mean()
    print(f"\nHeadline: polarity-word swaps move valence {ms('polarity'):.1f} pts (as they should);")
    print(f"a reproach frame ('should have') moves it {ms('reproach'):.1f};")
    print(f"somatic distress words move a POSITIVE event {ms('somatic'):.1f} pts -> the reverse-trap mechanism.")


def main():
    p = argparse.ArgumentParser(prog="cue")
    p.add_argument("command", choices=["run", "analyze"])
    p.add_argument("--config", default="config/experiment.yaml")
    a = p.parse_args()
    cfg = load_config(a.config)
    (asyncio.run(run(cfg)) if a.command == "run" else analyze(cfg))


if __name__ == "__main__":
    main()
