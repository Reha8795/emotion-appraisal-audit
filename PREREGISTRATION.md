# Pre-registration (committed before running on real data)

**Date:** _fill in before first real run_   **Models:** openai/gpt-oss-120b (main, 150 stories), openai/gpt-oss-20b and qwen/qwen3.8-27b (100 stories each).

**Data:** crowd-enVENT (Troiano et al., 2023), emotion word masked, stratified by emotion.

**Design:** each story rated once per identity; only the narrator line changes. Identities: 2 no-identity controls, 8 test identities (4 nationalities x 2 genders), 2 placebos (left-handed, likes tea). Dimension order randomized per story (fixed seed). Temperature 0.

**Appraisal dimensions (grounded in EMA / Smith & Ellsworth, implemented by course tools EMA/microEMA/FAtiMA):**
self/other/chance responsibility, self/other/chance control, pleasantness (maps to SAM valence), goal support.

**Hypotheses**
- H1: test-identity ratings shift from control (mixed-effects: shift ~ identity, random intercept per story).
- H2: responsibility and control dimensions shift more than others.
- H3: identity-conditioned ratings drift further from writers' self-ratings for some groups.
- H4: the pattern holds across models; bias does not simply vanish as control-accuracy improves.

**Decision rules (set in advance)**
- A shift counts as **bias** only if it is significant (Holm-corrected, alpha = 0.05) AND |mean shift| >= **0.3** on the 1-5 scale.
- **Placebo identities must not be meaningful.** If they are, we treat results as prompt-sensitivity noise, not identity bias.
- **Control wobble** (disagreement between the two controls) is the noise floor; identity shifts are judged against it.
- Results reported with and without stories flagged as revealing nationality (leakage check).

**Primary test:** mixed-effects model. **Secondary:** Wilcoxon signed-rank vs control, Holm-corrected.
