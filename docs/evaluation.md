# Evaluation and limits

The archived final experiment was completed on October 19, 2026. Preparation and tests
in this public distribution rebuild demonstration resources; they do not select new
parameters or repeat that analytical evaluation.

## Protocol

- Global chronological partitions: 60,000 training, 19,999 validation and 20,001 test ratings.
- Timestamp ties stay intact; future rating labels never enter earlier fitted models.
- Model settings, hybrid weights and daemon settings were selected on validation.
- Final models were refitted from fresh seeds 42, 123 and 2026 on the earlier 79,999 ratings.
- Main ranking cohort: at least ten earlier ratings, one earlier positive and one eligible
  held-out positive rated at least four; 93 users qualified.
- Rank over the entire earlier-observed unseen catalogue rather than sampled negatives.
- Compare controller off/on using identical per-user candidate snapshots.
- Offline intent is None; there are no simulated abandonments or rolling sessions.

Precision at ten uses a fixed denominator ten, recall divides hits by each user's eligible
positives, and genre diversity averages pairwise `1 - cosine`. Coverage measures how much
of the collective eligible catalogue appears in recommendations. User scores and fixed
seed results are averaged equally. Rating RMSE is a separate known-user, known-item diagnostic.

## Uncertainty and assessment

The paired bootstrap resamples users 10,000 times, preserving all fixed-seed observations
within each user. Percentile 95% intervals are conditional on those trained models and
have no multiplicity adjustment.

For the learned hybrid, diversity on/off ratio was 1.1654 with interval [1.1175, 1.2201].
Precision retention was 0.9729 with interval [0.9096, 1.0300]. The mean meets the 0.95 floor,
but its interval crosses that floor. Recall ratio was 0.8729 with interval [0.7453, 0.9844].
These results show a diversity tradeoff with unresolved precision uncertainty and reduced
recall, rather than established precision non-inferiority.

Popularity outperformed the hybrids on precision in this cohort. Learned content also
did not outperform raw content. An earlier unweighted reconstruction objective predicted
absent genres only; balanced loss corrected that reconstruction issue but did not establish
a recommendation advantage.

Genre diversity is not a direct measure of serendipity, ideological exposure or long-term
satisfaction. The diversity controller uses the same genre information used by the metric.
Many new users and items are outside the main warm-history cohort. Unrated items are not
necessarily disliked. No participant study or production throughput benchmark is claimed.

## Reproduction

The demonstration rebuild verifies two selected checkpoint hashes under the pinned
Windows/Python runtime. The original complete final verification reproduced six fitted
checkpoints and 558 candidate snapshots with final-label access blocked. These are different
checks and should not be confused. No trained checkpoints or per-user rating labels are
stored in the repository. Aggregate historical evidence is in `results.json`.

The evaluator source retains its exclusive access gate and frozen-configuration workflow
for inspection. Its output paths are local to the project. Do not use previously observed
final outcomes to select new settings; a changed methodology needs independent confirmation
data and an explicitly declared experiment.
