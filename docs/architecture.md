# Architecture

The pipeline separates data preparation, ranking, identity constraints, bounded diversity
control, and presentation. Both the command interface and Streamlit use the same service.

| COH element | Implementation |
| --- | --- |
| C Components | History, observed catalogue, collaborative/content models, hybrid and service |
| A Attributes | Ratings, genres, profile vectors, scores, explicit intent and session state |
| M Methods | Load, fit, score, filter, normalize, rank, rerank and export |
| N Neural components | Biased matrix factorization and balanced genre autoencoder |
| E Embedding component | Learned genre code and positive-history profile with optional intent blend |
| I Identity constraints | Exclude seen films, banned IDs and every film with a banned genre |
| T Trigger constraints | Low current diversity, low rolling five-list diversity or simulated abandonments |
| G Goal constraints | Relevance/diversity tradeoff with explicit goal status |
| D Constraint daemon | One-pass FilterBubbleDaemon with selection and termination traces |

## Scoring

Matrix factorization predicts the global rating mean plus user/item biases and a latent
dot product. The content branch uses a rating-weighted profile of movies rated four or
five. Candidate relevance is cosine similarity against either raw genre vectors or
four-dimensional learned codes.

Identity constraints operate before normalization and truncation. Each active stream is
min-max normalized across all eligible candidates; a constant stream receives 0.5. The
selected hybrid uses collaborative weight 0.75, with ascending movie ID as the tie-breaker.
The diversity controller receives the same top-hundred snapshot as its disabled control.

## Diversity control

The first selected item retains highest hybrid relevance. Each subsequent choice maximizes
`weight * relevance + (1 - weight) * novelty`, where novelty is one minus the maximum
raw-genre cosine similarity to already selected items. The controller performs at most
one pass and never introduces a film outside the eligible candidate pool.

It records candidates, before/after lists, trigger reasons, individual selections, unmet
targets and termination. Greedy selection does not guarantee a globally optimal set and
can reduce mean pairwise diversity for an individual list. Short lists are never padded
with invalid items. Unknown or insufficient-history profiles have labelled fallbacks.

## State and boundaries

Explicit discovery temporarily blends the historical profile with a genre centroid.
None or zero influence preserves the historical profile; a conflicting genre ban is
rejected. Trained model weights remain unchanged. Session events and five-list history
are stored separately by profile in the browser session.

Public output defaults use project-local directories. Model recipes contain relative
references. These distribution changes preserve the scoring rules and selected settings.
Private reports, academic identifiers and the development repository history are not
part of this source distribution.
