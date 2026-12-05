# Superseded first validation run (max_epochs = 25)

Kept for transparency. In this synthetic-only run 7 of 8 tagger configurations reached their best validation
span F1 at epoch 21-24 of 25, i.e. training was cut by the epoch cap rather than by early stopping. The tagger
cap was therefore raised to 60 (classifier unchanged) and the full search was re-run. This change was made
before the neural freeze and before the authentic labels were fetched; no authentic data was involved.
The selected first-run pipeline reached validation action F1 0.965, span F1 0.852, record F1 0.737.
