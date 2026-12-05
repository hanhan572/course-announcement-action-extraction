# Jacey Dai: Contributions (Stage 3, Neural NLP and Final Integration)

Jacey owned Stage 3, the last technical stage: the neural model family, the final common evaluation of all three
models, error analysis, the end-to-end demo and the final documentation. This page separates Jacey's own
decisions from work an LLM agent executed under Jacey's direction (details in
[`llm_usage/jacey.md`](../llm_usage/jacey.md)).

Legend: **Jacey** = done or decided by Jacey; **Claude Code** = Claude Opus 5.5 coding agent run by Jacey.

## 1. Decisions owned by Jacey
- Adopted the team's Stage 3 specification (GloVe + BiLSTM classifier + BiLSTM BIO tagger, dropout, early
  stopping, synthetic-only selection) as the requirements for this stage.
- Required the evaluation order: freeze the neural pipeline and publish the freeze before fetching the sealed
  authentic labels; use Royce's frozen baseline predictions and evaluator unchanged.
- Chose to complete the stage with an LLM coding agent and to publish it from Jacey's own GitHub account.

## 2. Work executed by Claude Code under Jacey's direction
- Neural preprocessing with the shared tokenizer, BIO conversion and offset-preserving decoding (round-trip
  tested on every synthetic record); GloVe 6B-100d preparation script.
- BiLSTM action classifier and BiLSTM BIO tagger (PyTorch, packed sequences, dropout, early stopping,
  gradient clipping); 8-configuration validation grid for each; validation-selected threshold and task-filtering
  policy; a random-embedding ablation on validation.
- Neural freeze manifest, label-free authentic inference, then the final common evaluation of all three models
  with group-level paired bootstrap intervals, synthetic-to-real comparison, rule-based error analysis and
  presentation figures.
- Unified CLI and Streamlit demo for all three models; one-command reproduction script; integration tests.
- Neural report, final analysis, final contributions document, README, submission checklist, presentation
  materials index and handoff summary.

## 3. Verification
- Data release, baseline freeze and baseline prediction hashes verified before use; authentic gold SHA-256
  checked against the release manifest after both freezes.
- Full test suite (data, baselines, neural, integration) run before the final commit.
- No independent human review of the Stage 3 code or of the error categories is recorded.
