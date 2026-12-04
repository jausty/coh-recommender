"""Validation-only evaluator with a fixed warm-history ranking cohort."""

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from .domain import DataError, Rating
from .pipeline import digest


def load_validation(prepared: Path, manifest: dict) -> tuple[Rating, ...]:
    # Deliberately no arbitrary partition argument and no test-file access.
    path = prepared / "validation.csv"
    if digest(path) != manifest["file_sha256"].get("validation.csv"):
        raise DataError("Prepared validation checksum mismatch")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = tuple(Rating(**{k: int(v) for k, v in row.items()}) for row in csv.DictReader(handle))
    if len(rows) != manifest["partitions"]["validation"]["ratings"]:
        raise DataError("Validation row count differs from manifest")
    if not rows or min(r.timestamp for r in rows) <= manifest["partitions"]["train"]["last_timestamp"]:
        raise DataError("Validation must strictly follow training")
    return rows


@dataclass(frozen=True)
class Cohort:
    positives: dict[int, frozenset[int]]
    counts: dict
    warm_ratings: tuple[Rating, ...]


def build_cohort(history: tuple[Rating, ...], held_out: tuple[Rating, ...]) -> Cohort:
    if not history or not held_out or max(r.timestamp for r in history) >= min(r.timestamp for r in held_out):
        raise DataError("Evaluation requires nonempty strictly ordered time partitions")
    train = defaultdict(list)
    validation = defaultdict(list)
    for r in history:
        train[r.user_id].append(r)
    for r in held_out:
        validation[r.user_id].append(r)
    catalogue = {r.movie_id for r in history}
    positives = {}
    excluded = Counter({"user_absent_from_training": 0, "fewer_than_ten_training_ratings": 0,
                        "no_positive_training_rating": 0, "no_eligible_held_out_positive": 0})
    cold_items = {r.movie_id for r in held_out if r.movie_id not in catalogue}
    seen_positives = 0
    for user, rows in sorted(validation.items()):
        earlier = train.get(user, [])
        seen = {r.movie_id for r in earlier}
        positive = {r.movie_id for r in rows if r.rating >= 4 and r.movie_id in catalogue and r.movie_id not in seen}
        seen_positives += sum(r.rating >= 4 and r.movie_id in seen for r in rows)
        if not earlier:
            excluded["user_absent_from_training"] += 1
        elif len(earlier) < 10:
            excluded["fewer_than_ten_training_ratings"] += 1
        elif not any(r.rating >= 4 for r in earlier):
            excluded["no_positive_training_rating"] += 1
        elif not positive:
            excluded["no_eligible_held_out_positive"] += 1
        else:
            positives[user] = frozenset(positive)
    warm = tuple(r for r in held_out if r.user_id in train and r.movie_id in catalogue)
    counts = {"validation_users": len(validation), "ranking_users": len(positives),
              "excluded_users_by_first_reason": dict(excluded),
              "cold_start_items": len(cold_items),
              "cold_item_rating_rows": sum(r.movie_id in cold_items for r in held_out),
              "cold_item_positive_rows": sum(r.rating >= 4 and r.movie_id in cold_items for r in held_out),
              "previously_seen_positive_rows": seen_positives,
              "warm_rating_rows_for_rmse": len(warm),
              "excluded_rating_rows_for_rmse": len(held_out) - len(warm),
              "eligible_positive_pairs": sum(map(len, positives.values()))}
    return Cohort(positives, counts, warm)


def ranking_metrics(recommended: list[int], relevant: frozenset[int], k: int = 10) -> dict:
    if type(k) is not int or k < 1 or len(recommended) > k or len(set(recommended)) != len(recommended):
        raise DataError("Invalid ranked list for metric calculation")
    if not relevant:
        raise DataError("Recall needs at least one eligible relevant item")
    hits = len(set(recommended).intersection(relevant))
    return {"hits": hits, "precision_at_10" if k == 10 else f"precision_at_{k}": hits / k,
            "recall_at_10" if k == 10 else f"recall_at_{k}": hits / len(relevant)}


def evaluate_ranking(model, cohort: Cohort) -> dict:
    if not cohort.positives:
        raise DataError("No eligible users for ranking evaluation")
    per_user = []
    covered = set()
    eligible_union = set()
    for user, positives in sorted(cohort.positives.items()):
        result = model.recommend(user)
        ids = [r["movie_id"] for r in result["recommendations"]]
        eligible = set(model.counts) - set(model.seen[user])
        if not set(ids).issubset(eligible) or result.get("fallback_reason"):
            raise DataError("Main cohort ranking violated eligibility or used fallback")
        if not positives.issubset(eligible):
            raise DataError("Held-out positives do not belong to this model's candidate set")
        covered.update(ids)
        eligible_union.update(eligible)
        per_user.append({"user_id": user, "relevant_count": len(positives),
                         "returned_count": len(ids), "movie_ids": ids,
                         **ranking_metrics(ids, positives)})
    return {"precision_at_10": fmean(r["precision_at_10"] for r in per_user),
            "recall_at_10": fmean(r["recall_at_10"] for r in per_user),
            "catalogue_coverage": len(covered) / len(eligible_union),
            "unique_recommended_movies": len(covered), "coverage_denominator": len(eligible_union),
            "users": len(per_user), "unfilled_positions": sum(10-r["returned_count"] for r in per_user),
            "per_user": per_user}


def rmse(predictions: list[float], rows: tuple[Rating, ...]) -> float:
    if len(predictions) != len(rows) or not rows or not all(math.isfinite(v) for v in predictions):
        raise DataError("RMSE requires equal nonempty finite predictions and ratings")
    return math.sqrt(fmean((prediction - row.rating)**2 for prediction, row in zip(predictions, rows)))
