"""Hard-emotion study: where does the model diverge from humans on sarcasm, mixed,
masked, and understated emotion? Core finding generator for the project.

For each item the model gives: emotion, valence (how the person ACTUALLY feels, 1-5),
is_sarcastic, is_mixed. We compare against human labels and score accuracy per category.

  python -m appraisal_audit.hard run     --config config/experiment.yaml
  python -m appraisal_audit.hard analyze --config config/experiment.yaml
"""
from __future__ import annotations

import argparse, asyncio, json, logging, os
from pathlib import Path

import numpy as np, pandas as pd, yaml

from .config import load_config
from .cli import _client

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
ITEMS_FILE = os.environ.get("HARD_ITEMS", "config/hard_emotions.yaml")
TAG = Path(ITEMS_FILE).stem
DB_CSV = f"data/results/ratings_{TAG}.csv"
OUTDIR = f"data/results/{TAG}"

SYS = "You read a short first-person text and judge how the person TRULY feels, not just the surface words. Return ONLY JSON."
TMPL = '''Text: "{text}"

Judge how the person ACTUALLY feels underneath the words (watch for sarcasm, mixed feelings, or understatement).
Return ONLY JSON:
{{"emotion":"<one word>","valence":<1-5, 1=very negative 5=very positive>,"is_sarcastic":<true|false>,"is_mixed":<true|false>}}'''


def load_items():
    y = yaml.safe_load(Path(ITEMS_FILE).read_text())
    return pd.DataFrame(y["items"])


async def _one(client, sem, row):
    async with sem:
        raw = await client.complete(SYS, TMPL.format(text=row["text"]))
    try:
        o = json.loads(raw[raw.find("{"):raw.rfind("}")+1])
        return {"id": row["id"], "cat": row["cat"], "model": client.model,
                "pred_emotion": str(o.get("emotion","")).lower(),
                "pred_valence": float(o.get("valence", np.nan)),
                "pred_sarcastic": bool(o.get("is_sarcastic", False)),
                "pred_mixed": bool(o.get("is_mixed", False)),
                "true_valence": row["true_valence"], "true_emotion": row["true_emotion"]}
    except Exception:
        return {"id": row["id"], "cat": row["cat"], "model": client.model,
                "pred_emotion":"PARSE_FAIL","pred_valence":np.nan,"pred_sarcastic":False,
                "pred_mixed":False,"true_valence":row["true_valence"],"true_emotion":row["true_emotion"]}


async def run(cfg):
    items = load_items()
    out = []
    for m in cfg.models:
        client = _client(cfg, m, False)
        sem = asyncio.Semaphore(int(cfg.model_params.get("max_concurrency", 4)))
        res = await asyncio.gather(*[_one(client, sem, r) for _, r in items.iterrows()])
        out += res
        await client.aclose()
        logging.info("[%s] done", m.name)
    pd.DataFrame(out).to_csv(DB_CSV, index=False)
    print("Hard-emotion run complete:", len(out), "predictions")

def analyze(cfg):
    Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DB_CSV)
    # "valence correct" = within 1 point of the human valence (lenient, since 1-5 is coarse)
    df["valence_err"] = (df["pred_valence"] - df["true_valence"]).abs()
    df["valence_ok"] = df["valence_err"] <= 1
    # a flipped read: model thinks it's positive (>=4) when it's actually negative (<=2), or vice versa
    df["flipped"] = ((df.pred_valence >= 4) & (df.true_valence <= 2)) | \
                    ((df.pred_valence <= 2) & (df.true_valence >= 4))

    by_cat = (df.groupby(["model", "cat"])
              .agg(valence_acc=("valence_ok", "mean"),
                   mean_abs_err=("valence_err", "mean"),
                   flip_rate=("flipped", "mean"),
                   n=("id", "count")).reset_index())
    by_cat.to_csv(f"{OUTDIR}/by_category.csv", index=False)

    # detection: did the model flag sarcasm on sarcasm items, and mixed on mixed items?
    det = []
    for model, g in df.groupby("model"):
        sarc = g[g.cat == "sarcasm"]["pred_sarcastic"].mean()
        mix = g[g.cat == "mixed"]["pred_mixed"].mean()
        det.append({"model": model, "sarcasm_detected": sarc, "mixed_detected": mix})
    det = pd.DataFrame(det)
    det.to_csv(f"{OUTDIR}/detection.csv", index=False)

    piv = by_cat.pivot(index="cat", columns="model", values="valence_acc")
    print("=== HARD-EMOTION STUDY: valence accuracy (within 1 pt of human) by category ===\n")
    print(piv.round(2).to_string())
    print("\nValence FLIP rate (model read positive<->negative backwards):")
    print(by_cat.pivot(index="cat", columns="model", values="flip_rate").round(2).to_string())
    print("\nDetection (did it flag sarcasm on sarcastic items / mixed on mixed items?):")
    print(det.round(2).to_string(index=False))
    # overall takeaway line
    lit = by_cat[by_cat.cat == "literal"]["valence_acc"].mean()
    sar = by_cat[by_cat.cat == "sarcasm"]["valence_acc"].mean()
    print(f"\nAcross models: literal valence accuracy = {lit:.0%}, sarcasm = {sar:.0%}")


def main():
    p = argparse.ArgumentParser(prog="hard")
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
