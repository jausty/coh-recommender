"""Read the archival 100K release without extracting untrusted archive paths."""

import hashlib
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .domain import GENRES, DataError, Movie, Rating, Split

ARCHIVE_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
OFFICIAL_MD5 = "0e33842e24a9c977be4e0107933c0723"
ARCHIVE_SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
REQUIRED_MEMBERS = ("ml-100k/u.data", "ml-100k/u.item", "ml-100k/README")


def parse_movies(text: str) -> tuple[tuple[Movie, ...], int]:
    movies: list[Movie] = []
    seen: set[int] = set()
    missing_genres = 0
    for line_no, line in enumerate(text.splitlines(), 1):
        parts = line.split("|")
        if len(parts) != 24:
            raise DataError(f"u.item line {line_no}: expected 24 pipe-separated fields")
        try:
            movie_id = int(parts[0])
            flags = tuple(int(value) for value in parts[5:])
        except ValueError as exc:
            raise DataError(f"u.item line {line_no}: invalid integer") from exc
        if movie_id <= 0 or movie_id in seen or not parts[1].strip():
            raise DataError(f"u.item line {line_no}: invalid or duplicate ID, or empty title")
        if any(value not in (0, 1) for value in flags):
            raise DataError(f"u.item line {line_no}: genre flags must be zero or one")
        genres = tuple(genre for genre, flag in zip(GENRES, flags) if flag)
        if not genres:
            genres = ("unknown",)
            missing_genres += 1
        movies.append(Movie(movie_id, parts[1], genres))
        seen.add(movie_id)
    if not movies:
        raise DataError("Movie catalogue is empty")
    return tuple(movies), missing_genres


def parse_ratings(text: str, movie_ids: set[int]) -> tuple[Rating, ...]:
    ratings: list[Rating] = []
    seen: set[tuple[int, int]] = set()
    for line_no, line in enumerate(text.splitlines(), 1):
        parts = line.split("\t")
        if len(parts) != 4:
            raise DataError(f"u.data line {line_no}: expected four tab-separated integers")
        try:
            user_id, movie_id, rating, timestamp = map(int, parts)
        except ValueError as exc:
            raise DataError(f"u.data line {line_no}: invalid integer") from exc
        key = (user_id, movie_id)
        if user_id <= 0 or timestamp <= 0 or rating not in range(1, 6):
            raise DataError(f"u.data line {line_no}: invalid user, timestamp, or rating")
        if movie_id not in movie_ids:
            raise DataError(f"u.data line {line_no}: unknown movie ID {movie_id}")
        if key in seen:
            raise DataError(f"u.data line {line_no}: duplicate user/movie pair {key}")
        seen.add(key)
        ratings.append(Rating(user_id, movie_id, rating, timestamp))
    if not ratings:
        raise DataError("Ratings are empty")
    return tuple(ratings)


def load_archive(path: Path) -> tuple[tuple[Movie, ...], tuple[Rating, ...], dict]:
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise DataError("Archive checksum mismatch; obtain the official MovieLens 100K ZIP")
    try:
        with ZipFile(path) as archive:
            # Whitelisted entries are read in memory; no extractall or demographics.
            for name in REQUIRED_MEMBERS:
                if archive.getinfo(name).file_size > 20_000_000:
                    raise DataError(f"Unexpected archive member size: {name}")
            movies, missing = parse_movies(archive.read("ml-100k/u.item").decode("latin-1"))
            ratings = parse_ratings(archive.read("ml-100k/u.data").decode("ascii"),
                                    {movie.movie_id for movie in movies})
    except (BadZipFile, KeyError, UnicodeError) as exc:
        raise DataError(f"Invalid MovieLens archive: {exc}") from exc
    users = Counter(row.user_id for row in ratings)
    if (len(ratings), len(users), len(movies)) != (100_000, 943, 1682):
        raise DataError("Unexpected counts for the pinned MovieLens 100K release")
    return movies, ratings, {
        "source_url": ARCHIVE_URL, "archive_sha256": digest,
        "official_md5": OFFICIAL_MD5, "ratings": len(ratings),
        "users": len(users), "movies": len(movies),
        "minimum_ratings_per_user": min(users.values()),
        "movies_with_missing_genres_mapped_to_unknown": missing,
        "movies_with_unknown_genre": sum("unknown" in m.genres for m in movies),
        "duplicate_titles": sum(n - 1 for n in Counter(m.title for m in movies).values()),
        "duplicate_user_movie_pairs": 0,
        "demographic_fields_loaded": False,
        "item_encoding": "latin-1", "item_delimiter": "|",
        "rating_encoding": "ascii", "rating_delimiter": "tab",
    }


def chronological_split(ratings: tuple[Rating, ...]) -> Split:
    """Nearest whole timestamp groups to 60% and 80%; never break timestamp ties.

    Equal-distance cuts prefer the earlier boundary. Each partition must be nonempty.
    """
    ordered = tuple(sorted(ratings, key=lambda r: (r.timestamp, r.user_id, r.movie_id)))
    boundaries = [i for i in range(1, len(ordered))
                  if ordered[i - 1].timestamp != ordered[i].timestamp]
    if len(boundaries) < 2:
        raise DataError("At least three distinct timestamps are needed for three partitions")
    size = len(ordered)
    first = min(boundaries[:-1], key=lambda i: (abs(i - .6 * size), i))
    second = min((i for i in boundaries if i > first),
                 key=lambda i: (abs(i - .8 * size), i))
    return Split(ordered[:first], ordered[first:second], ordered[second:])
