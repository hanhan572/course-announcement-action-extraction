# Royce Zhang: LLM Usage Log

## Royce's input

Royce supplied the Stage 2 specification and Evelyn's handoff. His specification set the comparison between keyword rules and TF-IDF logistic regression, required both baselines to use the same extraction rules, and defined the shared prediction and evaluation contracts. He specified that model selection use synthetic training and validation data and that authentic labels stay sealed until both model families were frozen.

## Usage record

| Date | Provider / model | Purpose | Prompt / template | Files affected | Human verification | Limitations |
|---|---|---|---|---|---|---|
| 2026-12-04–05 | Codex (OpenAI, GPT-6) | Implemented both classical systems, shared extraction and evaluation, and automated tests | Royce's Stage 2 specification and Evelyn's handoff | `configs/baselines.yaml`, `requirements-baselines.txt`, `src/baselines/`, `src/postprocessing/`, `src/evaluation/`, `scripts/baselines/`, `tests/baselines/` | Royce supplied the requirements and split constraints. Codex reviewed the implementation and ran 86 tests across Stages 1 and 2. | Codex wrote the Stage 2 implementation and tests in this session. Independent human code review is unrecorded. |
| 2026-12-04–05 | Codex (OpenAI, GPT-6) | Ran the synthetic validation search, examined synthetic errors, generated charts, froze the baselines, and ran authentic inference | Royce's instructions on tuning, evaluation, and freeze order | `models/baselines/`, `results/baselines/`, `docs/model_freeze_baselines.json` | Codex ran the release validator, checked hashes and offsets, reproduced the validation predictions, and validated 290 authentic predictions per model. | The keyword rules and the fitted scikit-learn pipeline generated all predictions locally. Codex examined synthetic examples during development. Authentic inputs were processed by the frozen code, and authentic gold stayed sealed. |
| 2026-12-04–05 | Codex (OpenAI, GPT-6) | Drafted the baseline report, contribution statement, LLM usage log, and Jacey's handoff | Royce's Stage 2 documentation requirements and the recorded outputs | `docs/baseline_report.md`, `docs/member_contributions/royce.md`, `docs/llm_usage/royce.md`, `docs/handoff_royce.md` | Codex cross-checked the report against the generated metrics and manifests. | The example error analysis in the report came from Codex's inspection of synthetic validation outputs. |
| 2026-12-05 | Codex (OpenAI, GPT-6) | Revised this disclosure to follow the team log format | Royce's request to use Evelyn's log as a reference and to make his own input clear | `docs/llm_usage/royce.md` | Royce specified the format reference and the disclosure goal. | This revision records the work completed so far. |

Dates use the session's local time. The exact Codex deployment identifier is unrecorded. See [Evelyn's log](evelyn.md) for synthetic data provenance and the [baseline report](../baseline_report.md) for implementation decisions and validation results.
