# Royce Zhang — Stage 2 contribution

Royce owned the classical baselines and shared evaluation for the IDS 703 team project. Royce supplied the project specification, stage boundaries, and Evelyn's handoff. OpenAI Codex implemented and ran the Stage 2 work for Royce as documented in the [LLM usage log](../llm_usage/royce.md).

- Verified the Stage 1 release and synthetic split hashes, confirmed the shared offset and tokenizer conventions, and kept authentic gold outside the Stage 2 workflow.
- Delivered the keyword/rule classifier and the fitted TF-IDF logistic regression classifier, with actual validation predictions, confusion matrices, feature coefficients, and configuration search results.
- Delivered TASK and DEADLINE extraction for the classical models, reusable task–deadline linking and normalization for all model families, and a strict prediction validator and evaluator.
- Recorded the synthetic-only model freeze and generated and validated one prediction per authentic input for each baseline.
- Delivered regression tests, the [baseline report](../baseline_report.md), a [freeze manifest](../model_freeze_baselines.json), and the [handoff to Jacey](../handoff_royce.md).
