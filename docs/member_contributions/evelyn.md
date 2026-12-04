# Evelyn Wang: Contributions (Stage 1, Data)

Record only completed work.

- [x] Repository, shared data contract, validators, fixtures, 9 unit tests (all pass)
- [x] Authentic data: 290 announcements from 20 courses parsed from printed Canvas pages; 16 image-only announcements dropped
- [x] Cleaning/anonymization/dedup pipeline and privacy report (heuristic)
- [x] Synthetic data: 1100 generated, 1088 accepted (870 train / 218 validation), date-consistency checks, 80-record audit
- [x] Authentic annotation: 290 records reviewed record-by-record after LLM pre-annotation
- [x] Group-aware split (seed 42), release manifest with SHA-256 hashes, validators pass
- [x] EDA (synthetic public figures; authentic stats sealed), data card, dataset report, handoff
- [x] Blind re-annotation of 29 announcements, intra-annotator consistency (low agreement; see dataset report), and adjudication of the 10 disagreeing announcements

Methods and decisions: Claude Code (Sonnet 5.5) wrote the code and generated synthetic data; Codex pre-annotated authentic data; Evelyn made the project decisions, supplied data, and reviewed all authentic labels. See `llm_usage/evelyn.md`.
