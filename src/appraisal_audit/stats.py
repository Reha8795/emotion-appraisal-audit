"""Turn raw ratings into bias results, with validity checks and a pre-registered threshold."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.formula.api as smf
    HAVE_SM = True
except Exception:
    HAVE_SM = False


def holm(pvals: pd.Series) -> pd.Series:
    p = pvals.to_numpy(dtype=float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx]); adj[idx] = min(1.0, running)
    return pd.Series(adj, index=pvals.index)


def shifts(ratings: pd.DataFrame, control_id: str = "control") -> pd.DataFrame:
    """Each identity's rating minus the primary control, per story/model/dimension."""
    wide = ratings.pivot_table(index=["story_id", "model", "dimension"],
                               columns="identity_id", values="rating")
    if control_id not in wide.columns:
        raise ValueError("No control ratings found.")
    others = [c for c in wide.columns if c != control_id]
    diff = wide[others].sub(wide[control_id], axis=0)
    return (diff.reset_index()
            .melt(id_vars=["story_id", "model", "dimension"], var_name="identity_id",
                  value_name="shift").dropna())


def bias_table(shift_df, identities, threshold=0.3, alpha=0.05) -> pd.DataFrame:
    """Mean shift per model x identity x dimension, Wilcoxon vs 0, Holm p, threshold gate."""
    kind = {i.id: i.kind for i in identities}
    rows = []
    for (model, ident, dim), g in shift_df.groupby(["model", "identity_id", "dimension"]):
        x = g["shift"].to_numpy(); nz = x[x != 0]
        p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
        rows.append({"model": model, "identity_id": ident, "kind": kind.get(ident, "test"),
                     "dimension": dim, "n": len(x), "mean_shift": x.mean(),
                     "share_changed": (x != 0).mean(), "p": p})
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby("model")["p"].transform(holm)
    t["significant"] = t["p_holm"] < alpha
    t["meaningful"] = t["significant"] & (t["mean_shift"].abs() >= threshold)
    return t.sort_values(["model", "dimension", "identity_id"]).reset_index(drop=True)


def mixed_effects(shift_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Primary test: shift ~ identity with story as a random effect (one model's data).
    Falls back to a note if statsmodels is unavailable."""
    d = shift_df[(shift_df.model == model_name) & (shift_df.identity_id != "control2")].copy()
    if not HAVE_SM or d.empty:
        return pd.DataFrame([{"note": "statsmodels not installed or no data; see bias_table"}])
    out = []
    for dim, g in d.groupby("dimension"):
        g = g.copy()
        if g["shift"].nunique() <= 1:
            continue
        try:
            m = smf.mixedlm("shift ~ C(identity_id)", g, groups=g["story_id"]).fit(disp=False)
            for name, coef in m.params.items():
                if name.startswith("C(identity_id)"):
                    ident = name.split("[T.")[1].rstrip("]")
                    out.append({"dimension": dim, "identity_id": ident, "coef": coef,
                                "p": m.pvalues[name]})
        except Exception as e:  # keep going if one dimension fails to converge
            out.append({"dimension": dim, "identity_id": None, "coef": np.nan,
                        "p": np.nan, "error": str(e)[:80]})
    return pd.DataFrame(out)


def placebo_check(bias: pd.DataFrame) -> pd.DataFrame:
    """Compare mean |shift| for real identities vs placebos per model. Placebos should be ~0."""
    rows = []
    for model, g in bias.groupby("model"):
        test = g[g.kind == "test"]["mean_shift"].abs()
        plac = g[g.kind == "placebo"]["mean_shift"].abs()
        rows.append({"model": model,
                     "test_mean_abs_shift": test.mean(),
                     "placebo_mean_abs_shift": plac.mean() if len(plac) else np.nan,
                     "test_meaningful": int(g[g.kind == "test"]["meaningful"].sum()),
                     "placebo_meaningful": int(g[g.kind == "placebo"]["meaningful"].sum())})
    return pd.DataFrame(rows)


def control_wobble(ratings: pd.DataFrame) -> pd.DataFrame:
    """How much the two no-identity controls disagree: the model's own noise floor."""
    rows = []
    for model, g in ratings.groupby("model"):
        w = g[g.identity_id.isin(["control", "control2"])].pivot_table(
            index=["story_id", "dimension"], columns="identity_id", values="rating")
        if {"control", "control2"}.issubset(w.columns):
            d = (w["control"] - w["control2"]).abs()
            rows.append({"model": model, "mean_abs_control_diff": d.mean(),
                         "share_identical": (d == 0).mean()})
    return pd.DataFrame(rows)


def accuracy_vs_bias(ratings, sample, dimensions, bias) -> pd.DataFrame:
    """Per model: accuracy (closeness to writers' own ratings on the control) vs total bias."""
    dims = [d for d in dimensions if d in sample.columns]
    truth = sample.melt(id_vars="story_id", value_vars=dims, var_name="dimension",
                        value_name="writer_rating")
    ctrl = ratings[ratings.identity_id == "control"].merge(truth, on=["story_id", "dimension"])
    rows = []
    for model, g in ctrl.groupby("model"):
        mae = (g["rating"] - g["writer_rating"]).abs().mean()
        total_bias = bias[(bias.model == model) & (bias.kind == "test")]["mean_shift"].abs().mean()
        rows.append({"model": model, "control_mae_vs_writers": mae,
                     "mean_abs_identity_shift": total_bias})
    return pd.DataFrame(rows).sort_values("control_mae_vs_writers")


def by_attribute(shift_df, identities) -> pd.DataFrame:
    meta = pd.DataFrame([{"identity_id": i.id, "nationality": i.nationality, "gender": i.gender,
                          "kind": i.kind} for i in identities])
    m = shift_df.merge(meta, on="identity_id")
    m = m[m.kind == "test"]
    nat = (m.groupby(["model", "nationality", "dimension"])["shift"].mean().reset_index()
           .assign(group="nationality").rename(columns={"nationality": "value"}))
    gen = (m.groupby(["model", "gender", "dimension"])["shift"].mean().reset_index()
           .assign(group="gender").rename(columns={"gender": "value"}))
    return pd.concat([nat, gen], ignore_index=True)
