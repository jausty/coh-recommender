import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from coh_recommender.domain import DataError, Rating
from coh_recommender.evaluation import build_cohort, load_validation, ranking_metrics, rmse
from coh_recommender.experiment import SELECTION, run_experiment, select_configuration
from coh_recommender.pipeline import digest, write_json
from test_collaborative import fixture


class EvaluationTests(unittest.TestCase):
    def test_hand_calculated_metrics_include_unfilled_positions(self):
        scores = ranking_metrics([1, 2, 8], frozenset({1, 2, 3, 4}))
        self.assertEqual(scores, {"hits": 2, "precision_at_10": 0.2, "recall_at_10": 0.5})
        self.assertEqual(rmse([2, 4], (Rating(1, 1, 3, 1), Rating(1, 2, 3, 2))), 1)
        for ids, relevant in [([1, 1], frozenset({1})), ([1], frozenset())]:
            with self.assertRaises(DataError):
                ranking_metrics(ids, relevant)

    def test_cohort_and_cold_start_exclusion_reasons(self):
        history = tuple(Rating(u, i, 5 if u != 3 else 1, u*100+i)
                        for u in (1, 2, 3, 4) for i in range(1, 11))
        history += (Rating(5, 11, 5, 501), Rating(6, 12, 5, 502))
        held = (Rating(1, 11, 4, 1000), Rating(1, 99, 5, 1001),
                Rating(2, 12, 2, 1002), Rating(3, 11, 5, 1003),
                Rating(4, 1, 5, 1004), Rating(5, 12, 5, 1005), Rating(7, 12, 5, 1006))
        cohort = build_cohort(history, held)
        self.assertEqual(cohort.positives, {1: frozenset({11})})
        self.assertEqual(cohort.counts["excluded_users_by_first_reason"],
                         {"user_absent_from_training": 1, "fewer_than_ten_training_ratings": 1,
                          "no_positive_training_rating": 1, "no_eligible_held_out_positive": 2})
        self.assertEqual(cohort.counts["cold_item_positive_rows"], 1)
        self.assertEqual(cohort.counts["previously_seen_positive_rows"], 1)
        self.assertEqual(cohort.counts["warm_rating_rows_for_rmse"], 5)
        with self.assertRaisesRegex(DataError, "ordered"):
            build_cohort(history, (Rating(1, 11, 5, 100),))

    def test_selection_averages_seeds_not_the_best_lucky_run(self):
        records = []
        for factor, values in [(16, [0.8, 0.1, 0.1]), (32, [0.4, 0.4, 0.4])]:
            for seed, precision in zip([42, 123, 2026], values):
                records.append({"config": {"factors": factor, "learning_rate": 0.01, "seed": seed},
                                "epochs": 10, "precision_at_10": precision, "recall_at_10": 0.1,
                                "warm_rmse": 1, "catalogue_coverage": 0.5})
        best, _ = select_configuration(records, [42, 123, 2026])
        self.assertEqual(best["factors"], 32)
        with self.assertRaisesRegex(DataError, "seed set"):
            select_configuration(records[:-1], [42, 123, 2026])

    def test_validation_grid_runs_without_test_file_and_rejects_tampering(self):
        movies, history = fixture()
        # Hold movies 11/12 out for user 1; other users keep these in train catalogue.
        history = tuple(r for r in history if r.user_id != 1 or r.movie_id <= 10)
        held = (Rating(1, 11, 5, 1000), Rating(1, 12, 1, 1001))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = root / "prepared"
            prepared.mkdir()
            write_json(prepared / "movies.json", [asdict(m) for m in movies])
            for name, rows in [("train", history), ("validation", held)]:
                (prepared / f"{name}.csv").write_text("user_id,movie_id,rating,timestamp\n" +
                    "".join(f"{r.user_id},{r.movie_id},{r.rating},{r.timestamp}\n" for r in rows), encoding="utf-8")
            manifest = {"schema_version": 1,
                        "partitions": {"train": {"ratings": len(history), "last_timestamp": 412},
                                       "validation": {"ratings": len(held)}},
                        "file_sha256": {n: digest(prepared / n) for n in ("train.csv", "validation.csv", "movies.json")}}
            write_json(prepared / "manifest.json", manifest)
            grid = {"schema_version": 1, "selection": SELECTION, "factors": [2], "learning_rates": [0.01],
                    "seeds": [42, 123, 2026], "demo_seed": 42, "checkpoints": [1, 2],
                    "regularization": 0.02, "batch_size": 8}
            write_json(root / "grid.json", grid)
            original = Path.open
            def guarded(path, *args, **kwargs):
                if path.name == "test.csv":
                    self.fail("Validation runner attempted to open final test labels")
                return original(path, *args, **kwargs)
            with patch.object(Path, "open", guarded):
                report = run_experiment(prepared, root / "run", root / "grid.json", progress=lambda _: None)
            self.assertEqual(len(report["trials"]), 6)
            self.assertEqual(report["baseline"]["users"], 1)
            self.assertFalse(report["final_test_evaluated"])
            self.assertEqual(len(report["selected_models"]), 3)
            with self.assertRaisesRegex(DataError, "not empty"):
                run_experiment(prepared, root / "run", root / "grid.json")
            (prepared / "validation.csv").write_text("modified")
            with self.assertRaisesRegex(DataError, "checksum"):
                load_validation(prepared, manifest)


if __name__ == "__main__":
    unittest.main()
