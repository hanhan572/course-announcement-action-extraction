# Data Card: Course Announcement Action Extraction

- **Objective:** convert Canvas course announcements into structured to-do items (actionable sentences, TASK/DEADLINE spans, normalized deadlines). Research question: can models trained on LLM-generated synthetic data generalize to authentic announcements?
- **Splits (actual, see `data_release_manifest.json`):** train 870 and validation 218 synthetic announcements (176 / 44 scenario groups); independent authentic test set of 290 announcements (282 duplicate groups).

## Provenance
- **Synthetic (train/validation):** generated with Claude Sonnet 5.5 through Claude Code subagents (no API key was available) on 2026-12-03, prompt version v2, 220 batches x 5 items (16 scenario families x 14 course types). 1100 generated, 1088 accepted, 12 rejected, 3 deadline spans auto-corrected. Character offsets are resolved programmatically, not taken from the LLM.
- **Authentic (test):** announcements printed from Canvas "Announcements" pages of 20 courses (Duke, Duke Kunshan, UIUC; 2023-2026), parsed from PDF. 16 image-only announcements were dropped. Math courses are about half of the sample.

## Annotation
- Guidelines: `annotation_guidelines.md`.
- **Synthetic labels** are LLM-produced; 80 records were audited in a stratified sample (74 correct, 6 minor issues) by Claude, not by a human.
- **Authentic labels** were pre-annotated by an LLM (Codex) and then reviewed by one human annotator (Evelyn Wang), record by record, in the local annotation tool (`_label_source`: 280 `llm_preannotation_human_reviewed`, 10 `llm_preannotation_human_adjudicated`). After the blind re-annotation, the 10 announcements on which the two passes disagreed were adjudicated by the same annotator against the guidelines (8 of them changed; test tasks 199 -> 194). The remaining 261 announcements were not re-checked against the blind pass. Pre-fill may anchor the annotator toward the LLM's labels (anchoring bias).
- No independent second annotator. A blind re-annotation of 29 announcements gave low intra-annotator agreement (sentence kappa 0.34, span F1 0.16, task-record F1 0.08; details in `dataset_report.md`), so authentic labels are noisy.

## Privacy
Heuristic redaction with `[PERSON]`, `[EMAIL]`, `[PRIVATE_URL]`, `[STUDENT_ID]` using instructor/TA names from syllabi plus pattern rules. Student names that are common words may be missed. Raw data stays local and git-ignored. The anonymized authentic test inputs (`test_inputs.jsonl`) are published in this public repository by the project owner's decision; the authentic labels are kept in a separate branch (`sealed/test-gold`). Authentic text was visible to Claude Code (parsing/inspection) and to Codex (pre-annotation); see `llm_usage/evelyn.md`.

## Deduplication and splits
Exact + near-duplicate grouping (3-gram Jaccard >= 0.8). Synthetic split 80/20 by scenario group, seed 42. All authentic data is test only. 0 cross-split group leakage, 0 synthetic-vs-real near duplicates.

## Known limitations
- LLM-generated synthetic labels; same model family produced and audited them.
- Authentic sample: one institution family, 20 courses, ~half math; titles excluded from the text; timestamps assume America/New_York display timezone; PDF printing removed paragraph and list structure.
- Authentic test set is small (290), so metric confidence intervals are wide.
- Synthetic-to-real domain shift is expected (synthetic text is cleaner, shorter, and has a higher task density); authentic statistics are kept sealed until models are frozen.
