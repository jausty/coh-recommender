import json
import tempfile
import unittest
from pathlib import Path

import torch

from coh_recommender.collaborative import FactorNetwork, MatrixFactorization, MFConfig
from coh_recommender.domain import DataError, Movie, Rating, Restrictions
from coh_recommender.evaluation import rmse

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def fixture():
    movies = tuple(Movie(i, f"Movie {i}", ("Horror" if i % 2 else "Comedy",)) for i in range(1, 16))
    history = tuple(Rating(u, i, 5 if u % 2 == i % 2 else 1, u * 100 + i)
                    for u in range(1, 5) for i in range(1, 13))
    return movies, history


class CollaborativeTests(unittest.TestCase):
    def test_prediction_and_sgd_step_match_hand_calculation(self):
        net = FactorNetwork(1, 1, 1, 3.0, 42)
        with torch.no_grad():
            net.user_factors.weight.fill_(0.2)
            net.item_factors.weight.fill_(0.3)
            net.user_bias.weight.fill_(0.1)
            net.item_bias.weight.fill_(-0.1)
        ids = torch.tensor([0])
        self.assertAlmostEqual(net(ids, ids).item(), 3.06, places=6)
        loss = net.loss(ids, ids, torch.tensor([4.0]), 0.02)
        self.assertAlmostEqual(loss.item(), 0.5 * (0.94**2 + 0.02 * 0.15), places=6)
        loss.backward()
        optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
        optimizer.step()
        for actual, expected in [(net.user_factors.weight.item(), 0.20278),
                                 (net.item_factors.weight.item(), 0.30182),
                                 (net.user_bias.weight.item(), 0.10938),
                                 (net.item_bias.weight.item(), -0.09058)]:
            self.assertAlmostEqual(actual, expected, places=6)

    def test_repeated_ids_accumulate_batch_gradients(self):
        net = FactorNetwork(1, 1, 2, 3, 42)
        net.loss(torch.tensor([0]), torch.tensor([0]), torch.tensor([4.0]), 0.02).backward()
        single = net.user_factors.weight.grad.clone()
        net.zero_grad()
        net.loss(torch.tensor([0, 0]), torch.tensor([0, 0]), torch.tensor([4.0, 4.0]), 0.02).backward()
        torch.testing.assert_close(net.user_factors.weight.grad, 2 * single)

    def test_learns_opposite_synthetic_preferences(self):
        movies, history = fixture()
        model = MatrixFactorization(movies, history, MFConfig(2, 0.02, 0.001, 8, 42))
        before = rmse(model.predict(history), history)
        model.train_until(100)
        self.assertLess(rmse(model.predict(history), history), 0.15)
        self.assertLess(rmse(model.predict(history), history), before / 10)

    def test_seed_and_resumed_epochs_reproduce_parameters(self):
        movies, history = fixture()
        first = MatrixFactorization(movies, history, MFConfig(factors=2))
        second = MatrixFactorization(movies, tuple(reversed(history)), MFConfig(factors=2))
        first.train_until(4)
        second.train_until(2)
        second.train_until(4)
        for key, value in first.network.state_dict().items():
            self.assertTrue(torch.equal(value, second.network.state_dict()[key]), key)

    def test_model_roundtrip_and_wrong_training_are_checked(self):
        movies, history = fixture()
        model = MatrixFactorization(movies, history, MFConfig(factors=2))
        model.train_until(2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.json"
            model.save(path, "train", "movies")
            copy = MatrixFactorization.load(path, movies, history, "train", "movies")
            self.assertEqual(model.predict(history), copy.predict(history))
            with self.assertRaisesRegex(DataError, "match"):
                MatrixFactorization.load(path, movies, history, "other", "movies")
            with self.assertRaisesRegex(DataError, "already exists"):
                model.save(path, "train", "movies")
            raw = json.loads(path.read_text())
            raw["state"]["global_mean"] = float("nan")
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(DataError, "non-finite"):
                MatrixFactorization.load(path, movies, history, "train", "movies")

    def test_constraints_ties_future_movies_and_fallback(self):
        movies, history = fixture()
        # User 5 has ten seen movies, leaving items 11 and 12; 13..15 are future.
        history += tuple(Rating(5, i, 5, 500+i) for i in range(1, 11))
        model = MatrixFactorization(movies, history, MFConfig(factors=2))
        model.train_until(1)
        with torch.no_grad():
            for parameter in model.network.parameters():
                parameter.zero_()
        self.assertEqual([r["movie_id"] for r in model.recommend(5)["recommendations"]], [11, 12])
        result = model.recommend(5, restrictions=Restrictions(genres=frozenset({"Horror"})))
        self.assertEqual([r["movie_id"] for r in result["recommendations"]], [12])
        self.assertEqual(model.recommend(999)["algorithm"], "popularity_fallback")
        self.assertEqual(model.recommend(999)["fallback_reason"], "user_absent_from_training")
        for user in (0, True, -1):
            with self.assertRaises(DataError):
                model.recommend(user)

    def test_short_history_and_no_positive_use_labelled_fallback(self):
        movies, history = fixture()
        history += (Rating(5, 1, 5, 501),)
        history += tuple(Rating(6, i, 2, 600+i) for i in range(1, 11))
        model = MatrixFactorization(movies, history, MFConfig(factors=2))
        model.train_until(1)
        self.assertEqual(model.recommend(5)["fallback_reason"], "fewer_than_ten_training_ratings")
        result = model.recommend(6, restrictions=Restrictions(frozenset({11})))
        self.assertEqual(result["fallback_reason"], "no_positive_training_rating")
        self.assertEqual([r["movie_id"] for r in result["recommendations"]], [12])

    def test_invalid_config_and_untrained_model_fail(self):
        for options in ({"factors": 0}, {"seed": True}, {"learning_rate": float("nan")},
                        {"regularization": -1}, {"batch_size": 0}):
            with self.subTest(options=options), self.assertRaises(DataError):
                MFConfig(**options)
        movies, history = fixture()
        with self.assertRaisesRegex(DataError, "Train or load"):
            MatrixFactorization(movies, history, MFConfig()).recommend(1)


if __name__ == "__main__":
    unittest.main()
