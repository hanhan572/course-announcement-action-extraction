# Evelyn Wang: LLM Usage Log

Evelyn was responsible for Stage 1 of the project, including project planning, dataset design, data collection, preprocessing, synthetic data generation, annotation management, data quality control, and documentation. LLMs were used as supporting tools for implementation, automation, and structured data generation.

The following sections document actual LLM usage during Stage 1 and Stage 4.

| Date | Provider / Model | Purpose | Prompt / Template | Files Affected | Human Oversight and Verification | Limitations |
|---|---|---|---|---|---|---|
| 2026-12-03 | ChatGPT (OpenAI; model not recorded) | Assisted Evelyn in structuring the project plan, organizing the sequential division of responsibilities, defining the shared data contract, and preparing implementation instructions for individual team members. | Evelyn's project planning conversation ([shared conversation](https://chatgpt.com/s/t_6b11d3b6ab848191b97f946ca0130d17)) | Project planning materials; no repository files directly generated | Evelyn established the project objectives and workflow, reviewed the proposed structure, and determined the final implementation plan. | Used for planning, organization, and documentation support. |
| 2026-12-03 | Claude Code (Claude Sonnet 5.5) | Supported Evelyn in implementing the Stage 1 data pipeline, configuration files, automated validation procedures, unit tests, and documentation templates. | Stage 1 implementation instructions from the team project plan | `src/data/*`, `scripts/data/*`, `tests/data/*`, `docs/*`, `configs/data.yaml` | Evelyn directed the implementation according to the project requirements. Automated verification included nine passing unit tests and dataset validation checks. | LLM-assisted code implementation and automated testing. |
| 2026-12-03 | Claude Code (Claude Sonnet 5.5) | Assisted Evelyn in processing collected Canvas announcement PDFs, extracting announcement text, and identifying potential anonymization issues. | Data extraction and preprocessing instructions | `data/raw`, `data/interim` (local only, Git-ignored) | Evelyn provided the source materials and reviewed all authentic announcement texts during the annotation process. | Authentic announcement text was accessible to Claude Code during parsing and inspection. |
| 2026-12-03 | Claude Sonnet 5.5 via Claude Code subagents | Assisted Evelyn in constructing the synthetic dataset through LLM-based announcement generation and preliminary annotation, following the professor's recommendation to use synthetic training data. | `src/data/generate.py: PROMPT` (version v2); batch prompts stored in `data/interim/manual_prompts/` | `data/interim/synthetic_*.jsonl`, `data/processed/train.jsonl`, `data/processed/validation.jsonl` | Evelyn oversaw the dataset construction workflow. Annotation consistency was checked through programmatic offset resolution, automated dataset validation, and an LLM-assisted stratified audit of 80 records. | Synthetic labels were LLM-generated. The same model family was used for generation and automated auditing. No authentic test announcements were used as generation examples or seeds. |
| 2026-12-03 | Codex (OpenAI; `gpt-5.6-luna`, as recorded in the session log) | Provided preliminary annotations for 290 anonymized authentic Canvas announcements to support Evelyn's manual annotation and quality-control process. | `docs/prompts/codex_preannotation.md` | `data/interim/real_llm_preannotations.jsonl` (local only) | Evelyn individually reviewed every announcement and its preliminary annotations using the annotation tool before approving the final gold labels (`_label_source=llm_preannotation_human_reviewed`). Evelyn retained responsibility for the final annotation decisions and test dataset quality. | Anonymized authentic announcement text was processed by an external LLM service. Preliminary annotations may introduce anchoring bias. |

## Synthetic Data Generation Settings

Evelyn managed the synthetic dataset construction process using an LLM-assisted manual-import workflow, consistent with the professor's recommendation to generate synthetic training data while reserving authentic announcements for independent evaluation.

| Setting | Configuration |
|---|---|
| Generation tool | Claude Code subagents |
| Model | Claude Sonnet 5.5 |
| Generation method | Manual-import workflow |
| Final prompt version | v2 |
| Generation configuration | 220 batches × 5 announcements |
| Temperature | Default; not directly configurable |
| Generation date | December 3, 2026 |
| Token and cost reporting | Unavailable for the selected generation workflow |

An initial six-batch pilot was conducted using prompt version v1 to assess generation and annotation quality. Following the pilot quality assessment, the generation instructions were refined to address inconsistent deadline span boundaries, particularly the inclusion of leading prepositions such as "by" in deadline expressions. The initial pilot records were discarded and regenerated using prompt version v2.

## Human Responsibility and Research Integrity

Evelyn retained primary responsibility for the Stage 1 research workflow, dataset construction decisions, authentic data review, annotation approval, and final dataset preparation.

LLMs supported code implementation, text processing, synthetic data generation, preliminary annotation, and automated quality assurance. Final authentic test annotations were individually reviewed by Evelyn rather than accepted directly from LLM-generated outputs.

The authentic test announcements were not used as examples or seeds for synthetic data generation. The distinction between synthetic training data and authentic evaluation data was maintained throughout dataset construction.

## Stage 4: Presentation LLM Usage

| Period | Provider / Model | Purpose | Human responsibility |
|---|---|---|---|
| Final presentation stage | ChatGPT (OpenAI; model not recorded) | Organized and refined presentation content and oral explanations for slides 1–4. | Evelyn supplied the technical content, research logic, and key findings, and retained responsibility for the final presentation. |
| Final presentation stage | ChatGPT (OpenAI; model not recorded) | Assisted with slide layout, dataset visualization design, reference verification, slide review, and standardized video-production prompts for the three members. | Evelyn selected and reviewed the presentation materials and checked the factual claims. |
