# Evelyn Wang: LLM Usage Log

Log every actual use. Do not add entries that did not happen.

| Date | Provider / model | Purpose | Prompt / template | Files affected | Human verification | Limitations |
|---|---|---|---|---|---|---|
| 2026-12-03 | Claude Code (Claude Sonnet 5.5) | Wrote Stage 1 data pipeline code, docs templates | Stage 1 task prompt from the team plan | `src/data/*`, `scripts/data/*`, `tests/data/*`, `docs/*`, `configs/data.yaml` | Code executed and unit-tested by Claude Code (9 tests pass); validators run on all datasets | Code written by the LLM; Evelyn's own code review is not recorded |
| 2026-12-03 | Claude Code (Claude Sonnet 5.5) | Parsed the user-provided printed Canvas announcement PDFs and inspected snippets/frequency lists to check anonymization | n/a | `data/raw`, `data/interim` (local only, git-ignored) | Evelyn must still review the privacy report | **Authentic announcement text was visible to Claude Code during parsing/inspection** (not sent to any other service) |
| 2026-12-03 | Claude Sonnet 5.5 via Claude Code subagents (no API key available) | Synthetic announcement + annotation generation (manual-import fallback) | `src/data/generate.py: PROMPT` (version v2), rendered per batch into `data/interim/manual_prompts/` | `data/interim/synthetic_*.jsonl`, `data/processed/train.jsonl`, `validation.jsonl` | Programmatic offset resolution and validators; 80-record stratified audit by Claude (not a human) | LLM-produced labels; same model family generated and audited them; no real announcements were used as prompt examples or seeds |
| 2026-12-03 | Codex (OpenAI), model `gpt-5.6-luna` (from the Codex session log of 2026-12-03) | Pre-annotation of the 290 authentic announcements (anonymized text) | `docs/prompts/codex_preannotation.md` | `data/interim/real_llm_preannotations.jsonl` (local) | Evelyn reviewed every record in the annotation tool before it became gold (`_label_source=llm_preannotation_human_reviewed`) | Anonymized authentic text was sent to an external LLM service; anchoring bias |

## Synthetic generation settings

provider: Claude Code subagents (manual-import path), model: claude-sonnet-5-5, prompt version: v2, 220 batches x 5 items, temperature: default (not controllable), date: 2026-12-03. Token/cost reporting unavailable (no API). A 6-batch pilot with prompt v1 was generated first; it was discarded and regenerated with v2 after the audit showed deadline spans included leading prepositions ("by Monday").
