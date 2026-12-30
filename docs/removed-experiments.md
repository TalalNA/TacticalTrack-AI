# Removal of higher-error experiments

At the user's request, higher-error experimental predictors added during this
session were removed from supported source modules and runnable comparisons.
The comparison criterion is aggregate MAE on the same reused recorded sessions,
using the retained residual candidate (0.626165) as the reference.

| Removed predictor or selection experiment | Recorded MAE |
|---|---:|
| Quantile median control | 0.673122 |
| Asymmetric quantile .65 | 0.750840 |
| Asymmetric quantile .8 | 0.923925 |
| Earlier cost-selected policy | 0.710147 |
| MiniROCKET | 1.109505 |
| MiniROCKET with personal context | 0.876401 |
| Flattened-sequence Ridge | 0.745724 |
| Shared personal residual | 0.668182 |
| Recent-error correction | 0.640174 |
| Temporal blend | 0.628157 |
| Earlier history-model selection | 0.676852 |
| Blend feature/settings/weight selection experiments | 0.679946–0.696699 |

This includes methods that reduced underestimation or improved over the original
blend but increased average error relative to the retained residual candidate.
No asymmetric point model, learned quantile band, sequence model or new selector
remains in the supported experiment runners. Their modules and associated tests
were removed, along with the sequence research dependency lock.

The original serving blend is preserved for compatibility. The lower-error
residual candidate remains experimental, without activation or policy changes.
Empirical interval diagnostics are retained because they copy the point score
unchanged. The retained replay reads saved predictions and does not train models.

Historical reports, forecasts, independent verifiers and evaluated source
snapshots remain as evidence. They are not supported predictors or promotion
instructions. Archival source snapshots live under reports, outside model
modules. Player data, saved serving artifacts and running services were untouched.

These are exploratory session-exertion comparisons, not proof of current-fatigue
accuracy or an assertion that every retained model improves every player.
