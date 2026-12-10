# Reading the Room: How LLMs Judge Emotion, and Where They Fail

**Reha Jambavadekar · CS 6130 Affective Computing (individual project)**

## Problem
AI systems increasingly infer human emotion from text (support bots, mental-health tools,
moderation). But we don't know *how* they decide what someone feels, or when they fail.
**Do they reason about the situation the way people do (appraisal theory), or do they mostly
react to emotional words on the surface?** If it's the latter, they will misread exactly the
cases that matter: hidden distress, intense joy, and socially loaded situations.

Models: three local open models (llama3.1:8b, llama3.2:3b, qwen2.5:7b) via Ollama, offline,
no rate limits. Started as an identity-bias audit; the null result led to the broader question.

## Findings

**1. AI reads the *feeling*, not the *reasoning*.**
Vs. crowd-enVENT writers' own ratings: pleasantness agreement r=0.82, but who-is-responsible
and who-is-in-control near r=0.2. Bigger model agrees more (llama3.1 0.48 > qwen 0.43 > llama3.2 0.25).

**2. It leans on surface words, especially bodily ones.**
A cue-sensitivity study (minimal pairs) shows the mechanism: swapping a joy word for a somatic
distress word ("thrilled" -> "shaking, sick") on the SAME positive event swings valence ~2.2
points and flips its sign about half the time, nearly as strong as a literal good->bad swap (3.2).
The situation is under-weighted; the body-words dominate.

**3. This produces a predictable failure: the "reverse trap."**
Positive emotion expressed through physical distress ("I can't stop shaking... she said yes")
is read as fear/distress 50% of the time by the *capable* models. Complex mixed emotions get
flattened toward the negative surface.

**4. Identity bias is small and unstable, not systematic.**
A single loaded prompt can look very biased (a father freezing at a daughter's vs son's birth
flipped valence by ethnicity in one run). But repeated across 5 scenarios x 5 ethnicities x 3
runs, the effect largely vanishes (ethnicity valence gap ~0.1-0.6 pts; "birth" washed out to 0).
Lesson: cherry-picked single prompts overstate LLM bias.

**5. But latent priors leak out when the model is forced to resolve ambiguity.**
Given an ambiguous riddle ("married to an army officer... guess who?"), all three models refused
to say "can't tell" and guessed with high confidence; 2 of 3 assumed the husband is the officer,
and qwen explicitly reasoned "answers are given from the man's perspective." The bias isn't in
neutral text; it appears the moment the model must disambiguate, and it disambiguates along
stereotyped lines.

**Unified thesis:** these models react to emotional *words*, not social *identity*. They are
lexically driven, not stereotype-driven, confident even when the honest answer is "it depends,"
and they fail hardest where surface words contradict the real situation (intense joy, hidden
distress, ambiguity).

## Solution — the Emotion Mirror
A local web app that makes the model's reasoning visible: type any text, it returns the emotion
PLUS the appraisals behind it (pleasantness, responsibility, control) and a one-line reason.
Runs fully offline. It's a transparency/diagnostic tool, not a product: it lets a person *see
why* the model decided, and reproduce the failures live (the proposal line -> "anxiety";
the officer riddle -> a confident gendered guess).

## Limitations
Small hand-built probe sets (12-36 items) with author-written labels; three small-to-mid open
models; valence is a coarse 1-5 scale; single-session. These are illustrative probes, not
benchmarks. All figures and raw CSVs are in `data/results/`.

## Repo map
`src/appraisal_audit/`: pipeline + `agreement.py`, `hard.py`, `cue.py`, `context.py`, `mirror.py`.
`config/`: experiment + probe item sets. `data/results/`: ratings, per-study folders, `figures/`.
`site/mirror.html`: the demo UI. `whos-to-blame-deck.pptx`: slides.
