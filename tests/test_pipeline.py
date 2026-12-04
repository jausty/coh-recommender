import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coh_recommender.cli import main
from coh_recommender.domain import DataError
from coh_recommender.pipeline import digest, load_training, prepare, write_json
from coh_recommender.popularity import PopularityRecommender

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/ml-100k.zip"


def fixture(path):
    path.mkdir()
    write_json(path / "movies.json", [{"movie_id": 1, "title": "Synthetic", "genres": ["Comedy"]}])
    (path / "train.csv").write_text("user_id,movie_id,rating,timestamp\n1,1,5,100\n", encoding="utf-8")
    write_json(path / "manifest.json", {
        "schema_version": 1, "partitions": {"train": {"ratings": 1}},
        "file_sha256": {name: digest(path / name) for name in ("train.csv", "movies.json")},
        "data_quality": {"archive_sha256": "synthetic"},
    })


class PreparedDataTests(unittest.TestCase):
    def test_train_loader_works_without_validation_or_test_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prepared"
            fixture(path)
            movies, history, _ = load_training(path)
            self.assertEqual(len(history), 1)
            self.assertEqual(len(movies), 1)
            self.assertFalse((path / "test.csv").exists())

    def test_modified_training_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prepared"
            fixture(path)
            with (path / "train.csv").open("a", encoding="utf-8") as handle:
                handle.write("2,1,5,101\n")
            with self.assertRaisesRegex(DataError, "checksum"):
                load_training(path)

    def test_prepare_cannot_overwrite_existing_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            original = path / "keep.txt"
            original.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(DataError, "not empty"):
                prepare(Path("unused.zip"), path)
            self.assertEqual(original.read_text(), "keep")

    def test_cli_writes_result_and_protects_prepared_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prepared"
            fixture(path)
            output = Path(temp) / "recommendation.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["recommend", "--prepared", str(path), "--user", "1", "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.read_text())["status"], "insufficient_eligible_candidates")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["recommend", "--prepared", str(path), "--user", "1", "--output", str(path / "train.csv")])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(len(load_training(path)[1]), 1)


@unittest.skipUnless(ARCHIVE.exists(), "Download official MovieLens ZIP to run integration tests")
class MovieLensIntegrationTests(unittest.TestCase):
    def test_official_data_pipeline_reproducibility_and_recommendations(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first"
            second = Path(temp) / "second"
            a = prepare(ARCHIVE, first)
            b = prepare(ARCHIVE, second)
            self.assertEqual(a, b)
            self.assertEqual(a["data_quality"]["ratings"], 100_000)
            self.assertEqual(a["data_quality"]["users"], 943)
            self.assertEqual(a["data_quality"]["movies"], 1682)
            self.assertEqual(sum(p["ratings"] for p in a["partitions"].values()), 100_000)
            train, val, test = [a["partitions"][key] for key in ("train", "validation", "test")]
            self.assertLess(train["last_timestamp"], val["first_timestamp"])
            self.assertLess(val["last_timestamp"], test["first_timestamp"])
            movies, history, _ = load_training(first)
            model = PopularityRecommender(movies, history)
            user = min(model.seen)
            result = model.recommend(user)
            self.assertEqual(len(result["recommendations"]), 10)
            recommended = {r["movie_id"] for r in result["recommendations"]}
            self.assertTrue(recommended.isdisjoint(model.seen[user]))
            self.assertTrue(recommended.issubset(model.counts))
            self.assertFalse(a["final_test_evaluated"])


if __name__ == "__main__":
    unittest.main()
