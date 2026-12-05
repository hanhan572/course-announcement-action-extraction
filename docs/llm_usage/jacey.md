# Jacey Dai: LLM Usage Log

## Jacey's input

Jacey supplied the Stage 3 specification (the team plan's Stage 3 prompt, written with ChatGPT during Evelyn's
planning conversation, see [Evelyn's log](evelyn.md)), Evelyn's and Royce's handoffs, and the instruction to
complete all Stage 3 work, open the sealed authentic labels only after both model families were frozen, and push
the result from Jacey's own GitHub account.

## Usage record

| Date | Provider / model | Purpose | Prompt / template | Files affected | Human verification | Limitations |
|---|---|---|---|---|---|---|
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Read the team plan and both handoffs; implemented the neural preprocessing, GloVe embedding preparation, BiLSTM classifier, BiLSTM BIO tagger, training/selection/freeze/test runner, and unit tests | Jacey's Stage 3 specification and the Stage 1/2 handoffs | `configs/neural.yaml`, `requirements-neural.txt`, `src/neural/`, `scripts/neural/`, `tests/neural/` | Jacey defined the task and the sealing rule. Automated checks: unit tests (BIO round trip on every training and validation record, padding invariance, contract validation) and the shared prediction validator. | Code was written by the LLM agent; no line-by-line human code review is recorded. |
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Ran the synthetic-only hyperparameter search, policy selection and embedding ablation; froze the neural pipeline; ran label-free authentic inference; then fetched the sealed gold, checked its SHA-256 and ran the final evaluation, bootstrap, error analysis and figures | Stage 3 tasks F–L of the specification | `models/neural/`, `results/neural/`, `results/final/`, `docs/model_freeze_neural.json` | Hash checks against the release, baseline and neural freeze manifests; the freeze commit was pushed before the gold branch was fetched. All models ran locally (PyTorch, scikit-learn); no LLM produced any prediction. | Error categories are cue-based heuristics written by the agent, not human annotations. The agent read authentic test text and gold labels only after the freeze, while writing the error analysis. |
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Built the unified CLI and Streamlit demo, reproduction script and integration tests | Stage 3 tasks E, M, P, Q | `src/pipeline/`, `scripts/integration/`, `tests/integration/` | Integration tests and CLI smoke runs on the synthetic fixtures. | The Streamlit app was smoke-tested headlessly, not used interactively by a person in this session. |
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Drafted the neural report, final analysis, final contributions document, README, submission checklist, presentation materials index and this log | Stage 3 tasks N, O, P, R, S | `docs/neural_report.md`, `docs/final_analysis.md`, `docs/final_contributions.md`, `docs/member_contributions/jacey.md`, `docs/llm_usage/jacey.md`, `docs/final_submission_checklist.md`, `docs/handoff_jacey.md`, `presentation/materials_index.md`, `README.md`, `requirements.txt` | Numbers in the documents were copied from the generated result files by the agent. | Interpretive text (possible causes of errors, generalization discussion) is the agent's analysis and should be checked by the team before the presentation. |

No paid API was called, no synthetic data was generated, and no LLM was used to produce predictions or labels in
Stage 3. Token counts and cost are not available for this workflow.
