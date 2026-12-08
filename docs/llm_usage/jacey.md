# Jacey Dai: LLM usage log

Jacey wrote the Stage 3 specification (from the team plan prepared with ChatGPT, see [Evelyn's log](evelyn.md)),
set the sealing order, read, ran and modified the code, checked the numbers, error analysis and figures, and
wrote the conclusions. Jacey's decisions are recorded in the [contribution statement](../member_contributions/jacey.md).

| Date | Provider / model | Purpose | Files affected | Human verification | Limitations |
|---|---|---|---|---|---|
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Implemented the neural preprocessing, GloVe preparation, BiLSTM classifier and BIO tagger, training and freeze runner, and unit tests | `configs/neural.yaml`, `requirements-neural.txt`, `src/neural/`, `scripts/neural/`, `tests/neural/` | Jacey read, ran and modified the code. Unit tests (BIO round trip on every synthetic record, padding invariance, contract validation) and the shared prediction validator. | Code was written mainly by the agent. |
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Ran the synthetic-only search, policy selection and embedding ablation; froze the pipeline; ran label-free authentic inference; after the freeze, fetched the gold, checked its hash and ran the final evaluation, bootstrap, error analysis and figures | `models/neural/`, `results/neural/`, `results/final/`, `docs/model_freeze_neural.json` | Jacey checked the numbers, error analysis and figures. Hash checks against all manifests; the freeze commit was pushed before the gold branch was fetched. All predictions came from local PyTorch and scikit-learn models. | Error categories are cue-based heuristics. The agent read authentic text and gold labels only after the freeze. |
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Built the CLI and Streamlit demo, reproduction script and integration tests | `src/pipeline/`, `scripts/integration/`, `tests/integration/` | Integration tests and CLI runs; Jacey ran the demo. | — |
| 2026-12-05 | Claude Code (Anthropic, Claude Opus 5.5) | Drafted the neural report, final analysis, README, checklist, handoff and contribution documents | `docs/`, `presentation/materials_index.md`, `README.md` | Numbers copied from the result files; Jacey checked them and wrote the conclusions. | Draft wording by the agent. |
| 2026-12-06 | Claude Code (Anthropic, Claude Opus 5.5) | Video segment for slides 7–10: captured a live local run of the frozen BiLSTM demo, rendered the silent video from Jacey's slides, checked it, and wrote a first narration draft | Local video files only (not in the repository) | Jacey made slides 7–10 and wrote and edited the final narration. Every number on screen was checked against the result files. | The plan and production prompt for the video were written with ChatGPT. |
| 2026-12-08 | Claude Code (Anthropic, Claude Opus 5.5) | Shortened the final contributions document to two pages and updated this log | `docs/final_contributions.md`, `docs/member_contributions/jacey.md`, `docs/llm_usage/jacey.md` | Jacey supplied the list of their own contributions and reviewed the text. | — |

No paid API was called, no synthetic data was generated, and no LLM produced predictions or labels in Stage 3.
Token counts and cost are not available for this workflow.
