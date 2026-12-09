# Work Process, Team Contributions and LLM Usage

**Project:** Course Announcement Action Extraction (IDS703, Duke, Custom Track) · **Team:** Evelyn Wang, Royce
Zhang, Jacey Dai · **Repository:** https://github.com/hanhan572/course-announcement-action-extraction

## 1. Work process

Canvas announcements mix general information with required actions and deadlines. We set out to turn an
announcement into a to-do list: classify each sentence as actionable or not, extract TASK and DEADLINE spans,
link them, and normalize dates. Following Prof. Sakaguchi's feedback, we trained only on LLM-generated synthetic
announcements and tested on 290 authentic ones, asking whether models trained on synthetic data generalize to
real course announcements. We compared keyword rules, TF-IDF logistic regression, and GloVe + BiLSTM models on
one shared post-processing and evaluation stack ([final analysis](final_analysis.md)).

The work was sequential, with one GitHub handoff per stage and fixed data contracts: **Stage 1** data (Evelyn),
**Stage 2** classical baselines and shared evaluation (Royce), **Stage 3** neural models and final evaluation
(Jacey), **Stage 4** slides and video (all). Authentic labels were kept in a separate `sealed/test-gold` branch
and fetched once, only after both model families were frozen (`docs/model_freeze_*.json`). This is held-out
evaluation by workflow, not a technically blind test.

## 2. Team breakdown

**Evelyn Wang (Stage 1, data).** Designed the dataset (synthetic training data plus an authentic test set),
collected announcements from 20 courses, reviewed all 290 authentic labels after LLM pre-annotation, did a blind
re-annotation of 29 announcements and adjudicated the disagreements, created the repository and published the
release (870 train / 218 validation synthetic; 290 authentic test). [Details](member_contributions/evelyn.md)

**Royce Zhang (Stage 2, classical NLP and shared evaluation).** Specified the classical comparison and the shared
prediction and evaluation contracts: keyword rules and TF-IDF logistic regression with one common extractor,
exact-span and task-record scoring, and synthetic-only tuning before the freeze. Delivered the baselines, the
shared linker and date normalizer, the validator and evaluator, the baseline freeze and the baseline report.
[Details](member_contributions/royce.md)

**Jacey Dai (Stage 3, neural NLP and final evaluation; team coordination).** Coordinated the team. Specified the
neural stage (GloVe + BiLSTM classifier and BIO tagger, synthetic-only selection) and the evaluation order
(freeze before opening the labels). Read, ran and modified the Stage 3 code; checked the reported numbers, the
error analysis and the figures; and wrote the conclusions. Made slides 7–10, wrote all of their content, and
wrote and edited the narration for them. [Details](member_contributions/jacey.md)

## 3. AI/LLM usage

Full logs: [Evelyn](llm_usage/evelyn.md), [Royce](llm_usage/royce.md), [Jacey](llm_usage/jacey.md).

| Use | Tool / model | Member | Human role |
|---|---|---|---|
| Project and stage planning; slide design, reference checking and video-production prompts | ChatGPT (OpenAI; model not recorded) | Evelyn; all | Members set goals and chose the plan |
| Synthetic data and labels (1,100 generated, 1,088 kept) | Claude Sonnet 5.5 (Claude Code subagents) | Evelyn | Programmatic offset checks; 80-record audit by Claude, not a person |
| Data pipeline, annotation tool, validators, docs | Claude Code (Claude Sonnet 5.5) | Evelyn | Evelyn directed; automated tests |
| Authentic label pre-annotation | Codex (OpenAI, `gpt-5.6-luna`) | Evelyn | Evelyn reviewed every record; blind subset check |
| Baselines, shared post-processing and evaluator, tests, docs | Codex (OpenAI, GPT-6) | Royce | Royce specified requirements; no independent code review recorded |
| Neural code, training runs, freeze, evaluation, error analysis, demo, draft docs | Claude Code (Claude Opus 5.5) | Jacey | Jacey specified requirements; read, ran and modified the code; checked numbers, errors and figures |
| Presentation content organization and wording | ChatGPT (OpenAI; model not recorded) | Evelyn; Royce | Members supplied the technical content and narrative logic; ChatGPT refined organization and expression |
| Jacey's video segment: demo screen capture, rendering, first narration draft | Claude Code (Claude Opus 5.5) | Jacey | Jacey made slides 7–10 and rewrote the narration |

No LLM produced a scored prediction: all predictions come from the locally run keyword rules, scikit-learn model
and PyTorch BiLSTM. Authentic announcement text was processed by Claude Code (parsing in Stage 1; error analysis
after the freeze in Stage 3) and by Codex (pre-annotation in Stage 1).

## 4. Verification, privacy and integrity

- Every authentic label was reviewed by Evelyn. Agreement on the blind 29-announcement subset was low (sentence
  kappa 0.34), so authentic scores are read cautiously.
- Each stage checked the release SHA-256 hashes; each freeze manifest records data, code, configuration and model
  hashes; the final evaluation re-checks the gold and frozen-prediction hashes. Automated tests cover every stage,
  and `python -m scripts.integration.reproduce_experiments` reruns the pipeline.
- Authentic data was heuristically anonymized; raw data stays local. Synthetic generation never used authentic
  announcements as seeds. No model, threshold or rule was changed after the labels were opened.

## 5. Presentation stage

Each member made and presented their own slides: Evelyn slides 1–4 (problem and data), Royce slides 5–6
(classical baselines) and Jacey slides 7–10 (neural model, results and demo). Jacey coordinated the deck and
the video. Jacey's segment includes a live run of the frozen BiLSTM in the project's Streamlit demo. Evelyn and Royce supplied their own presentation content and logic, using ChatGPT to organize and refine its expression. All three video segments were combined into the final presentation. The slides and video are provided separately for submission.
