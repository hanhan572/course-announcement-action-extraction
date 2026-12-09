# Royce Zhang: LLM usage log

Royce supplied the Stage 2 specification and Evelyn's handoff. His research decisions and responsibilities are recorded in the [contribution statement](../member_contributions/royce.md).

| Date | Provider / model | Purpose | Prompt / template | Files affected | Human verification | Limitations |
|---|---|---|---|---|---|---|
| 2026-12-04–05 | Codex (OpenAI, GPT-6) | Wrote the baselines, shared post-processing and evaluation, and tests. Reviewed the implementation, checked release hashes and offsets, and ran the release validator and 86 tests across Stages 1 and 2. | Stage 2 specification and Evelyn's handoff | `configs/baselines.yaml`, `requirements-baselines.txt`, `src/baselines/`, `src/postprocessing/`, `src/evaluation/`, `scripts/baselines/`, `tests/baselines/` | Independent code review unrecorded. | Codex authored the Stage 2 implementation and tests. |
| 2026-12-04–05 | Codex (OpenAI, GPT-6) | Ran the validation search, inspected synthetic errors, generated charts, reproduced validation predictions, froze the baselines, ran authentic inference, and validated 290 predictions per model. | Royce's tuning, evaluation, and freeze requirements | `models/baselines/`, `results/baselines/`, `docs/model_freeze_baselines.json` | Independent verification unrecorded. | Keyword rules and scikit-learn generated predictions locally. Frozen code processed authentic inputs, with authentic gold still sealed during Stage 2. |
| 2026-12-04–05 | Codex (OpenAI, GPT-6) | Drafted and revised the Stage 2 documentation. Cross-checked reported results against metric files and manifests. | Royce's documentation requests, Evelyn's log format, and recorded outputs | `docs/baseline_report.md`, `docs/handoff_royce.md`, `docs/member_contributions/royce.md`, `docs/llm_usage/royce.md` | Independent document review unrecorded. | The report's example error analysis came from Codex's inspection of synthetic validation outputs. |

Dates are local to the session. The exact Codex deployment identifier is unrecorded. [Evelyn's synthetic data disclosure](evelyn.md)

## Stage 4: Presentation LLM Usage

| Period | Provider / Model | Purpose | Human responsibility |
|---|---|---|---|
| Final presentation stage | ChatGPT (OpenAI; model not recorded) | Organized the presentation material and refined wording, clarity, and transitions for slides 5–6 and the associated oral explanations. | Royce supplied the technical content, experimental findings, and intended presentation logic, and retained responsibility for the final presentation. |
