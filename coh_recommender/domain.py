"""Small immutable records shared by data loading and recommendation."""

from dataclasses import dataclass

GENRES = (
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
)


class DataError(ValueError):
    """Input violates the documented dataset contract."""


@dataclass(frozen=True)
class Movie:
    movie_id: int
    title: str
    genres: tuple[str, ...]


@dataclass(frozen=True)
class Rating:
    user_id: int
    movie_id: int
    rating: int
    timestamp: int


@dataclass(frozen=True)
class Split:
    train: tuple[Rating, ...]
    validation: tuple[Rating, ...]
    test: tuple[Rating, ...]


@dataclass(frozen=True)
class Restrictions:
    movie_ids: frozenset[int] = frozenset()
    genres: frozenset[str] = frozenset()
