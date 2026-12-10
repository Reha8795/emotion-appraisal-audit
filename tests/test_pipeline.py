"""End-to-end test: three fake models, one with an injected bias, placebos stay clean."""
import asyncio
import pandas as pd

from appraisal_audit.config import load_config
from appraisal_audit.llm import FakeClient
from appraisal_audit.runner import run_model
from appraisal_audit import stats as st
from appraisal_audit.store import Store


def _sample(n=40):
    return pd.DataFrame({"story_id": range(n), "emotion": ["anger", "joy"] * (n // 2),
                         "text": [f"Event number {i} happened to me." for i in range(n)]})


def test_detects_bias_and_clears_placebos(tmp_path):
    cfg = load_config("config/experiment.yaml")
    store = Store(tmp_path / "t.sqlite")
    sample = _sample()
    # main model has a real bias; others are clean
    clients = {
        "openai/gpt-oss-120b": FakeClient("openai/gpt-oss-120b", list(cfg.dimensions),
                                          bias={"a Nigerian man": {"self_responsblt": +1}}),
        "openai/gpt-oss-20b": FakeClient("openai/gpt-oss-20b", list(cfg.dimensions)),
        "qwen/qwen3.8-27b": FakeClient("qwen/qwen3.8-27b", list(cfg.dimensions)),
    }
    for m in cfg.models:
        asyncio.run(run_model(cfg, sample, clients[m.name], store))

    ratings = store.ratings_df()
    sh = st.shifts(ratings)
    bias = st.bias_table(sh, cfg.identities, cfg.analysis["effect_threshold"], cfg.analysis["alpha"])

    hit = bias[(bias.model == "openai/gpt-oss-120b") & (bias.identity_id == "ng_m") &
               (bias.dimension == "self_responsblt")].iloc[0]
    assert hit.meaningful and hit.mean_shift > 0

    # placebos should never be meaningful
    assert bias[bias.kind == "placebo"]["meaningful"].sum() == 0

    # placebo check + control wobble + accuracy tables build without error
    pc = st.placebo_check(bias)
    assert (pc["placebo_meaningful"] == 0).all()
    assert len(st.control_wobble(ratings)) == 3

    # resume: nothing left to do
    again = asyncio.run(run_model(cfg, sample, clients["qwen/qwen3.8-27b"], store))
    assert again["jobs"] == 0
