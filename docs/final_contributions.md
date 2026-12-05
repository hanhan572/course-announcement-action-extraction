# Work Process, Individual Contributions and LLM Usage

**Project:** Course Announcement Action Extraction (IDS703, Duke University, Custom Track)
**Team:** Evelyn Wang, Royce Zhang, Jacey Dai
**Repository:** https://github.com/hanhan572/course-announcement-action-extraction

## 1. Project overview

Students receive Canvas announcements that mix general information with required actions and deadlines. We built
an NLP system that turns an announcement into a structured to-do list: it classifies each sentence as actionable
or informational, extracts TASK and DEADLINE spans, links them, and normalizes dates. Following Prof.
Sakaguchi's feedback, we trained only on LLM-generated synthetic announcements and evaluated on authentic
announcements, asking: *can NLP models trained on LLM-generated synthetic data generalize to authentic course
announcements?* Three approaches share one post-processing and evaluation stack: keyword rules, TF-IDF logistic
regression, and GloVe embeddings with BiLSTM sentence classification and BIO sequence labeling. Results are in
[`final_analysis.md`](final_analysis.md).

## 2. Work process

The technical work was strictly sequential, with one handoff per stage through GitHub and fixed data contracts:

1. **Stage 1, Evelyn (data):** dataset design, collection, synthetic generation, annotation, release
   (tag `stage1-data-final`) and [handoff](handoff_evelyn.md).
2. **Stage 2, Royce (classical NLP and evaluation):** two baselines, shared extraction, linking, normalization,
   prediction validator and evaluator; baselines frozen and authentic predictions produced without labels
   ([handoff](handoff_royce.md), PR #1).
3. **Stage 3, Jacey (neural NLP and integration):** BiLSTM models frozen on synthetic data, then the sealed
   authentic labels were opened and all three models were scored with the shared evaluator
   ([handoff](handoff_jacey.md)).
4. **Stage 4, all members:** slides and video (see section 7).

Test-label isolation was procedural: authentic labels lived only in the `sealed/test-gold` branch and were
fetched once, after the baseline freeze (`docs/model_freeze_baselines.json`) and the neural freeze
(`docs/model_freeze_neural.json`, pushed in its own commit before the fetch). This is held-out evaluation by
workflow, not a technically blind test.

## 3. Individual contributions

### Evelyn Wang (Stage 1, data)
Owned the research and data design (synthetic training data plus an authentic test set) and the release
decisions. Collected announcement PDFs from 20 courses she can access, reviewed all 290 authentic labels after
LLM pre-annotation, performed a blind re-annotation of 29 announcements and adjudicated the 10 disagreements,
created the repository and published the release (870 train, 218 validation synthetic; 290 authentic test).
Details: [`member_contributions/evelyn.md`](member_contributions/evelyn.md).

### Royce Zhang (Stage 2, classical NLP and shared evaluation)
Specified the classical comparison and the shared contracts. Delivered the keyword/rule classifier, the TF-IDF
logistic regression classifier (selected on synthetic validation, threshold 0.65), the shared rule-based span
extraction, task-deadline linker and date normalizer, the prediction validator and evaluator, the baseline
freeze and the label-free authentic predictions, and the baseline report.
Details: [`member_contributions/royce.md`](member_contributions/royce.md).

### Jacey Dai (Stage 3, neural NLP and final integration)
Delivered the GloVe 6B-100d embeddings, BiLSTM action classifier and BiLSTM BIO tagger with dropout and early
stopping, the validation-based model and policy selection, an embedding ablation, the neural freeze and
label-free authentic inference; then the final common evaluation of all three models with paired bootstrap
intervals, the synthetic-to-real analysis, error analysis, figures, the CLI and Streamlit demo, the reproduction
script, and the final documentation. Details: [`member_contributions/jacey.md`](member_contributions/jacey.md).

## 4. LLM usage disclosure

Full logs: [Evelyn](llm_usage/evelyn.md), [Royce](llm_usage/royce.md), [Jacey](llm_usage/jacey.md).

| Use | Tool / model | Stage, member | Human role |
|---|---|---|---|
| Project planning, stage prompts | ChatGPT (OpenAI; model not recorded) | Planning, Evelyn | Evelyn supplied the ideas and chose the plan |
| Synthetic data generation and labels (1,100 generated, 1,088 accepted) | Claude Sonnet 5.5 via Claude Code subagents | 1, Evelyn | Programmatic offset checks; 80-record audit by Claude (not human) |
| Data pipeline, annotation tool, validators, docs | Claude Code (Claude Sonnet 5.5) | 1, Evelyn | Evelyn directed; automated tests |
| Authentic label pre-annotation | Codex (OpenAI, `gpt-5.6-luna`) | 1, Evelyn | Evelyn reviewed every record; blind subset check |
| Baselines, shared post-processing and evaluator, tests, docs | Codex (OpenAI, GPT-6) | 2, Royce | Royce specified requirements; no independent code review recorded |
| Neural models, training, freeze, final evaluation, error analysis, demo, docs | Claude Code (Anthropic, Claude Opus 5.5) | 3, Jacey | Jacey specified requirements and the sealing order; no independent code review recorded |

No LLM produced any model prediction that is scored in this project: all predictions come from the locally run
keyword rules, scikit-learn model and PyTorch BiLSTM. Authentic announcement text was processed by Claude Code
(parsing, Stage 1; error analysis after the freeze, Stage 3) and by Codex (pre-annotation, Stage 1).

## 5. Human verification and reproducibility

- Every authentic label was reviewed by Evelyn; intra-annotator agreement on a blind 29-announcement subset was
  low (sentence kappa 0.34), so authentic scores are interpreted cautiously.
- Every stage verified the data release SHA-256 hashes; each freeze manifest records data, code, configuration
  and model hashes; the final evaluation re-checks the authentic gold hash and the frozen prediction hashes.
- Automated tests cover the data contract, baselines, evaluator, neural preprocessing and the integrated
  pipeline. `python -m scripts.integration.reproduce_experiments` re-runs validation, tests, retraining into a
  separate directory, label-free inference and (with authorized gold access) the final evaluation.
- Code written by LLM agents was checked through these tests and contract validators; independent line-by-line
  human code review is not recorded for Stages 2 and 3.

## 6. Data privacy and research integrity

Authentic announcements were heuristically anonymized; raw data stays local and git-ignored. The anonymized
authentic inputs are public in the repository by the owner's decision; authentic labels are kept in a separate
branch and the gold file is git-ignored locally. Synthetic generation never used authentic announcements as
seeds. No model, threshold, rule or policy was changed after the authentic labels were opened; one pre-freeze
change (the tagger's epoch cap) was made on synthetic validation evidence and is documented in
[`neural_report.md`](neural_report.md).

## 7. Presentation stage (to be completed after Stage 4)

> Placeholder for a short factual note on who prepared which slides, who recorded which part of the video, and
> any LLM use during slide/video preparation. Do not fill in before that work has happened.
