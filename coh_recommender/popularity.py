"""Transparent baseline: count training interactions, then enforce eligibility."""

from collections import Counter, defaultdict
import math
from types import MappingProxyType

from .domain import GENRES, DataError, Movie, Rating, Restrictions


class PopularityRecommender:
    algorithm = "popularity"
    explanation = "Ranked by training interaction count"
    score_meaning = "number of observed training ratings, not mean rating or probability"

    def __init__(self, movies: tuple[Movie, ...], history: tuple[Rating, ...], *,
                 allow_unknown_users: bool = False):
        if not history:
            raise DataError("Training history is empty")
        catalogue = {m.movie_id: Movie(m.movie_id, m.title, m.genres or ("unknown",)) for m in movies}
        if len(catalogue) != len(movies):
            raise DataError("Duplicate movie identifiers in catalogue")
        counts: Counter[int] = Counter()
        seen: dict[int, set[int]] = defaultdict(set)
        for row in history:
            if row.movie_id not in catalogue:
                raise DataError(f"Training history references unknown movie {row.movie_id}")
            counts[row.movie_id] += 1
            seen[row.user_id].add(row.movie_id)
        self.movies = MappingProxyType(catalogue)
        self.counts = MappingProxyType(dict(counts))
        self.seen = MappingProxyType({u: frozenset(ids) for u, ids in seen.items()})
        self.ranking = tuple(sorted(counts, key=lambda movie_id: (-counts[movie_id], movie_id)))
        self.history_end = max(row.timestamp for row in history)
        self.allow_unknown_users = allow_unknown_users

    def scores(self, user_id: int) -> dict[int, float]:
        return dict(self.counts)

    def eligible_candidates(self, user_id: int, k: int,
                            restrictions: Restrictions) -> tuple[list[int], dict]:
        """Apply hard constraints before any hybrid normalization or truncation."""
        if (type(user_id) is not int or user_id <= 0 or
                (user_id not in self.seen and not self.allow_unknown_users)):
            raise DataError("Select a positive user ID present in training history")
        if type(k) is not int or not 1 <= k <= 100:
            raise DataError("k must be an integer between 1 and 100")
        if not restrictions.movie_ids.issubset(self.movies):
            raise DataError("A banned movie ID does not exist in the catalogue")
        if not restrictions.genres.issubset(GENRES):
            raise DataError("A banned genre is not a recognized MovieLens genre")
        excluded = Counter({"already_rated": 0, "banned_movie": 0, "banned_genre": 0})
        eligible = []
        for movie_id in sorted(self.counts):
            movie = self.movies[movie_id]
            # Exclusive reason counts use this priority, without changing eligibility.
            if movie_id in self.seen.get(user_id, ()):
                excluded["already_rated"] += 1
            elif movie_id in restrictions.movie_ids:
                excluded["banned_movie"] += 1
            elif restrictions.genres.intersection(movie.genres):
                excluded["banned_genre"] += 1
            else:
                eligible.append(movie_id)
        return eligible, dict(excluded)

    def _result(self, user_id, k, restrictions, eligible, excluded, scores):
        rows = []
        for movie_id in sorted(eligible, key=lambda i: (-scores[i], i))[:k]:
            movie = self.movies[movie_id]
            rows.append({"rank": len(rows) + 1, "movie_id": movie_id,
                         "title": movie.title, "genres": list(movie.genres),
                         "score": scores[movie_id], "explanation": self.explanation})
        return {
            "algorithm": self.algorithm, "user_id": user_id, "requested_k": k,
            "returned_count": len(rows),
            "status": "ok" if len(rows) == k else "insufficient_eligible_candidates",
            "score_meaning": self.score_meaning,
            "history_end_timestamp": self.history_end,
            "observed_training_movies": len(self.ranking),
            "eligible_candidates": len(eligible),
            "excluded_counts": dict(excluded),
            "restrictions": {"movie_ids": sorted(restrictions.movie_ids),
                             "genres": sorted(restrictions.genres)},
            "recommendations": rows,
        }

    def recommend(self, user_id: int, k: int = 10,
                  restrictions: Restrictions | None = None) -> dict:
        restrictions = restrictions or Restrictions()
        eligible, excluded = self.eligible_candidates(user_id, k, restrictions)
        scores = self.scores(user_id)
        if set(scores) != set(self.counts) or not all(math.isfinite(v) for v in scores.values()):
            raise DataError("Scores must be finite and cover exactly the observed training catalogue")
        return self._result(user_id, k, restrictions, eligible, excluded, scores)
