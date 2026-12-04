"""Transparent raw-genre cosine similarity and mean pairwise dissimilarity."""
from itertools import combinations
import math

from .domain import DataError, GENRES


class GenreDiversity:
    def __init__(self, movies):
        self.genres = {}
        for movie in movies:
            labels = movie.genres or ('unknown',)
            if movie.movie_id in self.genres or len(set(labels)) != len(labels) or not set(labels).issubset(GENRES):
                raise DataError('Diversity requires unique movie IDs and recognized nonduplicate genres')
            self.genres[movie.movie_id] = frozenset(labels)
        self._similarities = {}

    def similarity(self, first, second):
        key = (min(first, second), max(first, second))
        if key not in self._similarities:
            try:
                a, b = self.genres[first], self.genres[second]
            except KeyError as exc:
                raise DataError('Unknown movie in diversity calculation') from exc
            self._similarities[key] = min(1., max(0., len(a & b)/math.sqrt(len(a)*len(b))))
        return self._similarities[key]

    def mean_dissimilarity(self, ids):
        ids = tuple(ids)
        if len(set(ids)) != len(ids) or not set(ids).issubset(self.genres):
            raise DataError('Diversity list must contain distinct known movies')
        # A single item cannot supply a pairwise observation; do not fabricate zero.
        if len(ids) < 2:
            return None
        return sum(1-self.similarity(a,b) for a,b in combinations(ids,2))/(len(ids)*(len(ids)-1)/2)
