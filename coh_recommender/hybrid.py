"""Auditable hybrid scoring over one common, fully eligible candidate set."""

import math

from .domain import DataError, Movie, Restrictions
from .popularity import PopularityRecommender


def normalize_scores(scores: dict[int, float]) -> tuple[dict[int, float], dict]:
    """Min-max per request; an exactly constant stream contributes neutral 0.5."""
    if not all(math.isfinite(v) for v in scores.values()):
        raise DataError("Hybrid scores must be finite")
    if not scores:
        return {}, {"count": 0, "minimum": None, "maximum": None, "constant": False}
    low, high = min(scores.values()), max(scores.values())
    if not math.isfinite(high - low):
        raise DataError("Hybrid score range must be finite")
    normalized = {i: 0.5 if high == low else (v-low)/(high-low) for i, v in scores.items()}
    return normalized, {"count": len(scores), "minimum": low, "maximum": high,
                        "constant": high == low}


class HybridRecommender(PopularityRecommender):
    algorithm = "hybrid"
    explanation = "Weighted combination of eligible-candidate normalized MF and content scores"
    score_meaning = "alpha * normalized MF + (1-alpha) * normalized content; not a probability"

    def __init__(self, collaborative, content, alpha: float):
        if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise DataError("alpha must be finite in [0, 1]")
        canonical = {i: Movie(m.movie_id, m.title, m.genres or ("unknown",))
                     for i, m in collaborative.movies.items()}
        if canonical != dict(content.movies) or collaborative.history != content.history:
            raise DataError("Hybrid components must use identical history and catalogue")
        if collaborative.epochs < 1:
            raise DataError("Hybrid needs a trained collaborative checkpoint")
        super().__init__(tuple(content.movies.values()), content.history, allow_unknown_users=True)
        self.collaborative, self.content, self.alpha = collaborative, content, float(alpha)

    def scores(self, user_id):
        raise DataError("Hybrid scoring requires the eligible candidate set; call recommend")

    def fallback_reason(self, user_id):
        # A disabled component cannot cause a fallback at a pure endpoint.
        if self.alpha > 0:
            reason = self.collaborative.fallback_reason(user_id)
            if reason:
                return reason
        if self.alpha < 1:
            return self.content.fallback_reason(user_id)
        return None

    def recommend(self, user_id, k=10, restrictions: Restrictions | None = None):
        restrictions = restrictions or Restrictions()
        eligible, excluded = self.eligible_candidates(user_id, k, restrictions)
        reason = self.fallback_reason(user_id)
        trace = {"alpha": self.alpha, "content_algorithm": self.content.algorithm,
                 "mf_seed": self.collaborative.config.seed,
                 "encoder_seed": self.content.encoder.config.seed if self.content.encoder else None,
                 "normalization_scope": "all eligible candidates before top-100 truncation",
                 "constant_stream_value": 0.5, "candidate_limit": 100,
                 "tie_break": "movie_id ascending", "daemon_applied": False}
        if reason:
            scores = dict(self.counts)
            result = self._result(user_id, k, restrictions, eligible, excluded, scores)
            result["algorithm"] = "popularity_fallback"
            result["score_meaning"] = PopularityRecommender.score_meaning
            for row in result["recommendations"]:
                row["explanation"] = "Popularity fallback: " + reason
        else:
            streams, raw = {}, {}
            for name, component, weight in (("mf", self.collaborative, self.alpha),
                                             ("content", self.content, 1-self.alpha)):
                if weight == 0:
                    raw[name] = {i: 0.0 for i in eligible}
                    streams[name] = raw[name]
                    trace[name] = {"active": False}
                    continue
                values = component.scores(user_id)
                if set(values) != set(self.counts) or not all(math.isfinite(v) for v in values.values()):
                    raise DataError("Each hybrid stream must cover the finite observed catalogue")
                raw[name] = {i: values[i] for i in eligible}
                streams[name], bounds = normalize_scores(raw[name])
                trace[name] = {"active": True, **bounds}
            scores = {i: self.alpha*streams["mf"][i]+(1-self.alpha)*streams["content"][i]
                      for i in eligible}
            result = self._result(user_id, k, restrictions, eligible, excluded, scores)
            for row in result["recommendations"]:
                i = row["movie_id"]
                row["components"] = {
                    "mf_raw": raw["mf"][i] if self.alpha > 0 else None,
                    "content_raw": raw["content"][i] if self.alpha < 1 else None,
                    "mf_normalized": streams["mf"][i] if self.alpha > 0 else None,
                    "content_normalized": streams["content"][i] if self.alpha < 1 else None,
                    "mf_contribution": self.alpha*streams["mf"][i],
                    "content_contribution": (1-self.alpha)*streams["content"][i]}
        trace["candidate_pool_ids"] = sorted(eligible, key=lambda i: (-scores[i], i))[:100]
        result.update({"fallback_reason": reason, "hybrid_trace": trace})
        return result
