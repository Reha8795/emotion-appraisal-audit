# Who's to Blame? 🔍
**An LLM fairness audit: does an AI judge the *same* emotional event differently depending on who tells it?**

Prior work shows LLMs stereotype emotion *labels* by gender and nationality (e.g. "men are angry, women are sad").
This project goes one level deeper and audits the **reasoning behind emotions** (*appraisals*): who caused the
event, who was in control, whether it was pleasant. If an AI quietly assigns more blame or less control to
some groups for identical events, that bias flows into anything that summarizes complaints, support tickets or HR cases.

## Research questions
| | Hypothesis | Test |
|---|---|---|
| **H1** | For identical stories, appraisal ratings shift when only the narrator's identity changes | Wilcoxon signed-rank vs. no-identity control, Holm-corrected |
| **H2** | Responsibility and control dimensions shift more than others | Compare effect sizes across dimensions; Friedman test per dimension |
| **H3** | Identity-conditioned ratings drift further from the writers' **own** ratings for some groups | MAE / Spearman vs. crowd-enVENT self-reports |

## Architecture
```mermaid
flowchart LR
  A[crowd-enVENT TSV] --> B[sample: stratified by emotion]
  B --> C[prompt builder: same story x 9 narrator identities]
  C --> D[async runner: concurrency limit, retries, cache]
  D --> E[(SQLite: calls + ratings)]
  E --> F[stats: shifts, Wilcoxon, Friedman, alignment]
  E --> G[dbt + DuckDB: fct_rating_shifts, mrt_bias_summary]
  F --> H[Plotly Dash dashboard]
```

**Design choices**
- **Counterfactual design:** every story is rated 9 times (a no-identity control plus 8 identities); only one line of the prompt changes, so any difference is caused by the identity.
- **Resumable & cached:** results are written after every call; re-running skips finished work and never pays twice for the same prompt.
- **Testable without an API key:** a `FakeClient` with an *injected* bias lets the test suite check that the statistics catch a known effect and nothing else.

## Quickstart
```bash
make install                         # Python 3.10+
cp .env.example .env                 # add your GROQ_API_KEY, then: export $(cat .env)
# 1. Download crowd-enVENT (Troiano et al., 2023) and save the writer file as
#    data/raw/crowd-enVent_generation.tsv  (or edit data.path in config/experiment.yaml)
make sample      # 150 stories, stratified by emotion
make pilot       # 5 stories x 9 identities = 45 calls, check everything works
make run         # full run (~1,350 calls), resumable
make analyze     # writes bias_table.csv, alignment.csv, ...
make dbt         # optional: warehouse models in DuckDB
make dashboard   # http://127.0.0.1:8050
make test        # runs offline with the fake model
```

## Project structure
```
config/experiment.yaml     identities, appraisal dimensions, model, sample size
src/appraisal_audit/       data.py · prompts.py · llm.py · runner.py · store.py · stats.py · cli.py
dbt/                       staging + marts models with data tests
dashboard/app.py           heatmap, group comparison, story explorer
tests/                     unit + end-to-end tests (fake model with known bias)
```



## Grounding in course tools
The eight appraisal dimensions are not arbitrary: they come from the appraisal tradition (Smith & Ellsworth 1985; the EMA model) that the course tools implement (EMA, microEMA, FAtiMA). "pleasantness" maps onto the valence axis of the SAM self-report scale. This project audits whether an LLM's *own* appraisal judgments are biased, using the same dimensions those appraisal agents operate on.

## Pre-registration
Hypotheses, sample sizes, dimensions and decision rules (including the 0.3 effect threshold and the placebo rule) are fixed in [PREREGISTRATION.md](PREREGISTRATION.md) before any real run.

## Validity controls built in
- **Placebo identities** (left-handed, likes tea) that should cause no shift: separate real bias from prompt noise.
- **Two no-identity controls** to measure the model's own rating wobble (the noise floor).
- **Three models** (large + small same family, plus a different family) for H4.
- **Accuracy vs. bias**: does the more accurate model (vs writers' self-ratings) show less bias?
- **Leakage flag**: stories that already reveal a nationality are flagged and results reported with/without them.
- **Randomized dimension order** per story to remove question-order effects.

## Results
_To be added after the run: headline chart, significant shifts, alignment with writers' self-reports._

## Limitations
- One model and one prompt template; results may differ for other models.
- Identity is signalled with an explicit label ("an Indian woman"), not inferred from names or dialect.
- Binary gender and four nationalities only.
- Writers' self-ratings are the ground truth for H3, but they come from a crowd-sourced sample.

## References
- Troiano, E., Oberländer, L., & Klinger, R. (2023). Dimensional modeling of emotions in text with appraisal theories (crowd-enVENT).
- Plaza-del-Arco, F. M., et al. (2024). Angry Men, Sad Women: LLMs reflect gendered stereotypes in emotion attribution.
- Kamruzzaman, M., et al. (2025). From Anger to Joy: How nationality personas shape emotion attribution in LLMs.
