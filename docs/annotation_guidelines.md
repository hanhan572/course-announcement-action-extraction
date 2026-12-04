# Annotation Guidelines (v1)

Written before final annotation. Applies to synthetic (prompted + audited) and authentic (manual) data.

## Labels

- **Actionable (1):** the sentence expresses a concrete required student action. **Informational (0):** otherwise.
- **TASK:** minimal meaningful contiguous span expressing a required student action (e.g. `submit Homework 4`).
- **DEADLINE:** temporal expression associated with a required task. Dates unrelated to required tasks are not annotated.

## Decisions

| Case | Convention |
|---|---|
| "Please submit Homework 4 by Friday." | actionable; TASK `submit Homework 4`; DEADLINE `Friday` |
| "Lecture slides are now available." | informational |
| Optional ("You may attend the optional review") | not actionable, no task |
| Negation ("You do not need to submit...") | not actionable, no task |
| "Complete the survey." | task, no deadline (`null`) |
| "Submit HW3 and complete the survey by Monday." | two tasks, one shared DEADLINE entity |
| "Please finish the quiz. It is due tomorrow." | sentence 1 actionable; deadline in sentence 2 is linked to the task |
| "Submit the essay sometime next week." | task; DEADLINE keeps the vague text; normalized = null |
| "Students who missed the exam must contact the instructor." | actionable; task span is the contiguous action `contact the instructor`; the condition stays in the sentence (convention) |
| Conditional / multiple deadlines / cross-sentence / mixed sentences / implicit instructions | annotate required actions only; a task with several applicable deadlines gets one task record each |
| Revised or cancelled deadline | annotate only the currently applicable deadline; cancelled task is not a task |

## Normalization (conservative, same for all data)

- today = local posting date; tomorrow = posting date + 1 day.
- Fully specified dates keep their precision. Missing-year dates resolve only when unambiguous from posting context.
- Weekday expressions ("Friday") resolve only under the convention of Royce's shared normalizer; in gold labels they are resolved to the **next occurrence strictly after the posting date** when the context is unambiguous, otherwise null.
- Ambiguous expressions ("soon", "sometime next week") -> null. Date-only stays date-only; never fabricate a timestamp.

## Process

Authentic data: LLM pre-annotation (Codex, `docs/prompts/codex_preannotation.md`) followed by record-by-record review by a single human annotator (Evelyn). Blind re-annotation of a random ~10% subset was planned to estimate **intra-annotator** consistency (not inter-annotator agreement) and was completed (see `dataset_report.md`); agreement was low, so the 10 disagreeing announcements were adjudicated. Lack of a second annotator and possible anchoring on the pre-fill are documented limitations.
