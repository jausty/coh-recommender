import tempfile
import unittest
from pathlib import Path

from coh_recommender.data import chronological_split, load_archive, parse_movies, parse_ratings
from coh_recommender.domain import DataError, Rating


def movie_line(movie_id=1, title="Café", flags=None):
    flags = flags if flags is not None else [0, 1] + [0] * 17
    return "|".join([str(movie_id), title, "", "", ""] + [str(x) for x in flags])


class LoaderTests(unittest.TestCase):
    def test_real_item_format_and_accented_title(self):
        movies, missing = parse_movies(movie_line())
        self.assertEqual(movies[0].title, "Café")
        self.assertEqual(movies[0].genres, ("Action",))
        self.assertEqual(missing, 0)

    def test_missing_genres_have_explicit_fallback(self):
        movies, missing = parse_movies(movie_line(flags=[0] * 19))
        self.assertEqual(movies[0].genres, ("unknown",))
        self.assertEqual(missing, 1)

    def test_invalid_movie_records_fail(self):
        cases = ["", "1\tTitle", movie_line(0), movie_line(title=" "),
                 movie_line(flags=[2] + [0] * 18), movie_line() + "\n" + movie_line()]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DataError):
                parse_movies(text)

    def test_rating_fields_and_relationship(self):
        self.assertEqual(parse_ratings("1\t2\t4\t100", {2}), (Rating(1, 2, 4, 100),))

    def test_invalid_ratings_fail_without_silent_dropping(self):
        cases = ["", "1,2,4,100", "x\t2\t4\t100", "0\t2\t4\t100",
                 "1\t2\t6\t100", "1\t2\t4\t0", "1\t9\t4\t100",
                 "1\t2\t4\t100\n1\t2\t3\t101"]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DataError):
                parse_ratings(text, {2})

    def test_archive_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corrupted.zip"
            path.write_bytes(b"not the pinned MovieLens archive")
            with self.assertRaisesRegex(DataError, "checksum"):
                load_archive(path)


class ChronologyTests(unittest.TestCase):
    def test_exact_fraction_when_boundaries_allow(self):
        rows = tuple(Rating(i, 1, 4, i) for i in range(1, 11))
        split = chronological_split(rows)
        self.assertEqual([len(split.train), len(split.validation), len(split.test)], [6, 2, 2])
        self.assertEqual(split.train + split.validation + split.test, rows)

    def test_timestamp_group_crossing_target_is_not_split(self):
        times = [10] * 2 + [20] * 5 + [30] + [40] * 2
        rows = tuple(Rating(i + 1, 1, 4, t) for i, t in enumerate(times))
        split = chronological_split(rows)
        self.assertEqual([len(split.train), len(split.validation), len(split.test)], [7, 1, 2])
        self.assertLess(max(r.timestamp for r in split.train), min(r.timestamp for r in split.validation))
        self.assertLess(max(r.timestamp for r in split.validation), min(r.timestamp for r in split.test))

    def test_input_order_cannot_change_partition(self):
        rows = tuple(Rating(i, 1, 4, i // 2 + 1) for i in range(1, 21))
        self.assertEqual(chronological_split(rows), chronological_split(tuple(reversed(rows))))

    def test_insufficient_time_groups_fail(self):
        for rows in [(), (Rating(1, 1, 4, 10),), (Rating(1, 1, 4, 10), Rating(2, 1, 4, 20))]:
            with self.subTest(rows=rows), self.assertRaises(DataError):
                chronological_split(rows)


if __name__ == "__main__":
    unittest.main()
