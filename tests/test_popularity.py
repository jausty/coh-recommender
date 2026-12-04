import unittest

from coh_recommender.domain import DataError, Movie, Rating, Restrictions
from coh_recommender.popularity import PopularityRecommender


class PopularityTests(unittest.TestCase):
    def setUp(self):
        self.movies = (
            Movie(1, "Already rated", ("Comedy",)), Movie(2, "Two interactions A", ("Action", "Drama")),
            Movie(3, "Two interactions B", ("Comedy",)), Movie(4, "One interaction", ("Drama",)),
            Movie(5, "Future movie", ("Action",)),
        )
        self.history = (Rating(1, 1, 5, 10), Rating(2, 2, 1, 11), Rating(3, 2, 2, 12),
                        Rating(2, 3, 5, 13), Rating(3, 3, 5, 14), Rating(2, 4, 5, 15))
        self.model = PopularityRecommender(self.movies, self.history)

    def ids(self, result):
        return [row["movie_id"] for row in result["recommendations"]]

    def test_hand_counted_popularity_and_tie_breaking(self):
        result = self.model.recommend(1)
        self.assertEqual(self.ids(result), [2, 3, 4])
        self.assertEqual([r["score"] for r in result["recommendations"]], [2, 2, 1])
        # Ratings 1 and 2 still count as interactions; this is not mean-rating ranking.
        self.assertEqual(result["excluded_counts"]["already_rated"], 1)

    def test_future_catalogue_movie_never_recommended(self):
        self.assertNotIn(5, self.ids(self.model.recommend(1)))
        self.assertNotIn(5, self.model.counts)

    def test_banned_movie_and_any_matching_genre_are_excluded(self):
        result = self.model.recommend(1, restrictions=Restrictions(frozenset({3}), frozenset({"Drama"})))
        self.assertEqual(self.ids(result), [])
        self.assertEqual(result["status"], "insufficient_eligible_candidates")
        self.assertEqual(result["excluded_counts"], {"already_rated": 1, "banned_movie": 1, "banned_genre": 2})

    def test_short_list_is_not_padded_with_invalid_movies(self):
        result = self.model.recommend(1, k=10)
        self.assertEqual(result["returned_count"], 3)
        self.assertEqual(result["status"], "insufficient_eligible_candidates")
        self.assertEqual(len(set(self.ids(result))), 3)

    def test_k_limits_and_unknown_users(self):
        for user, k in [(0, 10), (999, 10), (True, 10), (1, 0), (1, 101), (1, 1.5)]:
            with self.subTest(user=user, k=k), self.assertRaises(DataError):
                self.model.recommend(user, k)

    def test_invalid_restrictions_fail_instead_of_being_ignored(self):
        for restrictions in [Restrictions(frozenset({999})), Restrictions(genres=frozenset({"Actoin"}))]:
            with self.subTest(restrictions=restrictions), self.assertRaises(DataError):
                self.model.recommend(1, restrictions=restrictions)

    def test_repeated_calls_do_not_mutate_training_state(self):
        before = self.model.recommend(1)
        self.model.recommend(1, restrictions=Restrictions(frozenset({2})))
        self.assertEqual(before, self.model.recommend(1))
        with self.assertRaises(TypeError):
            self.model.counts[2] = 999

    def test_valid_result_stops_at_k_and_still_counts_all_eligible(self):
        result = self.model.recommend(1, k=1)
        self.assertEqual(self.ids(result), [2])
        self.assertEqual(result["eligible_candidates"], 3)
        self.assertEqual(result["status"], "ok")

    def test_empty_training_and_bad_foreign_key_fail(self):
        for rows in [(), (Rating(1, 999, 5, 10),)]:
            with self.subTest(rows=rows), self.assertRaises(DataError):
                PopularityRecommender(self.movies, rows)


if __name__ == "__main__":
    unittest.main()
