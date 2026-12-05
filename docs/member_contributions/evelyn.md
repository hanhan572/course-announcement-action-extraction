# Evelyn Wang: Contributions (Stage 1, Data Construction)

Evelyn owned Stage 1: everything that produces the datasets Royce and Jacey build on. This page records, for each part, who had the idea or made the decision and who executed it. LLM tools are listed explicitly (details in `docs/llm_usage/evelyn.md`).

Legend: **Evelyn** = done by Evelyn personally; **Claude Code** = Claude Sonnet 5.5 (code and synthetic data); **Codex** = OpenAI Codex (`gpt-5.6-luna`, pre-annotation).

## 1. Ideas and decisions owned by Evelyn
- **Research and data design.** The ideas of the data stage are Evelyn's: build a new dataset for the Custom Track, use LLM-generated synthetic data for training/validation (following Prof. Sakaguchi's feedback of Nov 23) with an independent authentic test set, and ask whether models trained on synthetic data generalize to real announcements. Evelyn supplied these ideas to ChatGPT, which was used only to organize them into the written plan format (task breakdown, shared data contract layout, per-stage prompts); see LLM usage.
- **Source of authentic data.** Evelyn chose to build the test set from announcements of 20 courses she has access to (Duke, Duke Kunshan, UIUC), exported as printed Canvas pages, and supplied all of them.
- **Scale and trade-offs.** Evelyn chose 1,000 synthetic announcements (instead of 3,000) given time and cost, and chose to keep going with the 290 authentic announcements that were usable instead of waiting for 300.
- **Label-quality workflow.** Evelyn decided to have Codex pre-annotate the authentic data and to review every label herself (the review-with-pre-fill workflow was recommended by Claude Code and adopted by Evelyn), to run a blind re-annotation check, and to adjudicate the disagreements.
- **Release decisions.** Evelyn decided to keep the repository public, to publish the anonymized `test_inputs.jsonl` on `main`, and to keep `test_gold.jsonl` in a separate branch until the models are frozen. She also set up the GitHub repository and invited the team.

## 2. Work Evelyn executed personally
- Collected and supplied the announcement PDFs and course syllabi (used to build the instructor/TA redaction list).
- Reviewed **all 290** authentic labels record by record in the annotation tool (every label became gold only after her confirmation).
- Re-annotated a random 29-announcement subset blind (no pre-fill) and adjudicated the 10 announcements on which the two passes disagreed (8 changed).
- Ran the Codex pre-annotation step and chose the annotation conventions through review (e.g. what counts as a required task).
- Created the GitHub repository, published the final data release, and communicated the handoff to teammates.

## 3. Work executed by LLM tools under Evelyn's direction
- **Claude Code:** wrote the repository structure, data contract validators, PDF importer, cleaning/anonymization and deduplication code, the annotation and adjudication tool, group-aware splitting, manifest and EDA code, tests, and the data documentation. Generated the synthetic announcements and their annotations (220 batches via subagents; 1,088 accepted) and audited an 80-record sample (a model audit, not a human one).
- **Codex:** pre-annotated the 290 authentic announcements (task spans, deadline spans, normalized dates).

## 4. Verification Evelyn performed
- Human review of every authentic label; blind re-annotation and adjudication (intra-annotator agreement was low: sentence kappa 0.34, span F1 0.16, task-record F1 0.08, so authentic labels are noisy).
- Datasets validated with automated checks (0 invalid records, 0 group leakage, 0 synthetic-vs-real near duplicates) and 9 unit tests.

## 5. Final outputs
870 train / 218 validation (synthetic) and 290 authentic test announcements; manifest with SHA-256 hashes; data contract, annotation guidelines, data card, dataset report, handoff, and the synthetic EDA figures.
