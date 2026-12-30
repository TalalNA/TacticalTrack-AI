# Sequence experiment retired

The MiniROCKET and flattened-sequence predictors, training runner, tests and
research dependency lock were removed at the user's request because their
recorded aggregate errors exceeded the retained residual candidate.

The original results remain at `reports/sequence-models/REPORT.md` as historical
evidence. The source snapshots there are archival, not supported predictors.
`scripts/verify_sequence_models.py` can audit those saved results without
training or loading a sequence model. See [the removal record](removed-experiments.md).
