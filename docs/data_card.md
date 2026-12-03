# Data Card: Course Announcement Action Extraction

STATUS: TEMPLATE. Replace every `TODO` with actual values after running the pipeline. Do not leave invented numbers.

- **Objective:** convert announcements into structured to-do items (actionable sentences, TASK/DEADLINE spans, normalized deadlines).
- **Provenance:** synthetic = LLM-generated (provider/model: TODO, prompt version v1, dates: TODO); authentic = Canvas announcements from courses accessible to the team (TODO count, TODO course types).
- **Collection:** read-only Canvas API or authorized manual export (`src/data/canvas.py`).
- **Synthetic generation:** `src/data/generate.py`; offsets resolved programmatically; scenario-family group ids.
- **Annotation:** see `annotation_guidelines.md`. Synthetic labels are LLM-produced and only partly audited; authentic labels are manually verified by one annotator.
- **Privacy:** `[PERSON]`, `[EMAIL]`, `[PRIVATE_URL]`, `[STUDENT_ID]` placeholders; heuristic, human-reviewed; raw data never committed; real text never sent to external LLMs.
- **Dedup/splits:** exact + near-duplicate (3-gram Jaccard >= 0.8) grouping; group-aware 80/20 synthetic split, seed 42; all authentic data is the independent test set.
- **Sizes:** TODO (see `data_release_manifest.json`).
- **Limitations:** LLM label noise; single annotator; authentic sample from few courses/institution; synthetic-to-real domain shift; heuristic anonymization.
