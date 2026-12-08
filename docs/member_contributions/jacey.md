# Jacey Dai — Stage 3 contribution and team coordination

Jacey owned Stage 3, the last technical stage: the neural model family, the final common evaluation of all three
models, error analysis, the demo and the final documentation. Jacey also coordinated the team and made slides
7–10 of the presentation.

## Research decisions and own work
- Specified the neural stage: GloVe 6B-100d embeddings, a BiLSTM sentence classifier and a BiLSTM BIO tagger
  with dropout and early stopping, and model selection on synthetic validation only.
- Set the evaluation order: freeze and publish the neural pipeline before fetching the sealed authentic labels,
  and score all three models with Royce's frozen predictions and evaluator unchanged.
- Read, ran and modified the Stage 3 code.
- Checked the reported numbers, the error analysis and the figures against the result files, and wrote the
  conclusions of the project.
- Made slides 7–10 and wrote all of their content; wrote and edited the narration for them.
- Coordinated the team across the four stages.

## Implementation with Claude Code
Claude Code (Claude Opus 5.5) implemented the neural preprocessing, both BiLSTM models, the validation searches,
the embedding ablation, the freeze and label-free inference, the final evaluation with bootstrap intervals, the
error-analysis script and figures, the CLI and Streamlit demo, the reproduction script and tests, and drafted the
Stage 3 documents. For the video it captured the live demo and rendered Jacey's segment. Details:
[LLM usage log](../llm_usage/jacey.md).

## Verification
- Release, baseline-freeze and baseline-prediction hashes verified before use; the authentic gold SHA-256 was
  checked against the release manifest after both freezes.
- Full test suite (data, baselines, neural, integration) run before the final commit.
- The error categories are rule-based heuristics; they were checked by Jacey but not annotated by a person.
