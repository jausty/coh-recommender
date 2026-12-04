"""Genre reconstruction and rating-weighted positive-history content profiles."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .domain import DataError, GENRES, Movie, Rating, Restrictions
from .pipeline import write_json
from .popularity import PopularityRecommender

EPS = 1e-8


def genre_matrix(movies: tuple[Movie, ...]) -> torch.Tensor:
    rows = []
    for movie in movies:
        genres = movie.genres or ("unknown",)
        if len(set(genres)) != len(genres) or not set(genres).issubset(GENRES):
            raise DataError("Movie has duplicate or unrecognized genres")
        rows.append([float(g in genres) for g in GENRES])
    return torch.tensor(rows, dtype=torch.float32).reshape(len(rows), len(GENRES))


def weighted_profile(vectors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if (vectors.ndim != 2 or weights.ndim != 1 or len(vectors) != len(weights) or not len(weights)
            or not torch.isfinite(vectors).all() or not torch.isfinite(weights).all()
            or not (weights > 0).all()):
        raise DataError("Profile requires finite vectors and positive weights of matching length")
    return (vectors * weights[:, None]).sum(dim=0) / weights.sum()


def cosine_scores(profile: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    if (profile.ndim != 1 or candidates.ndim != 2 or candidates.shape[1] != len(profile)
            or not torch.isfinite(profile).all() or not torch.isfinite(candidates).all()):
        raise DataError("Cosine similarity requires compatible finite vectors")
    # An individual zero candidate gets score zero; no division by zero or NaN.
    return F.cosine_similarity(candidates, profile.unsqueeze(0), dim=1, eps=EPS).clamp(-1, 1)


@dataclass(frozen=True)
class EncoderConfig:
    dimensions: int = 4
    hidden: int = 12
    learning_rate: float = 0.01
    weight_decay: float = 0.0001
    seed: int = 42
    loss_mode: str = "unweighted"
    positive_weight_cap: float = 20.0

    def __post_init__(self):
        if type(self.dimensions) is not int or not 1 <= self.dimensions < len(GENRES):
            raise DataError("Encoder dimensions must be an integer in 1..18")
        if type(self.hidden) is not int or not self.dimensions <= self.hidden <= 128:
            raise DataError("Hidden width must be an integer at least the code width, at most 128")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise DataError("seed must be an integer in 0..2**32-1")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 0.1:
            raise DataError("Invalid encoder learning rate")
        if not math.isfinite(self.weight_decay) or not 0 <= self.weight_decay <= 1:
            raise DataError("Invalid encoder weight decay")
        if self.loss_mode not in ("unweighted", "balanced"):
            raise DataError("Encoder loss must be unweighted or balanced")
        if not math.isfinite(self.positive_weight_cap) or not 1 <= self.positive_weight_cap <= 100:
            raise DataError("Positive weight cap must be finite in 1..100")


class GenreNetwork(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.encoder = nn.Sequential(nn.Linear(len(GENRES), config.hidden), nn.Tanh(),
                                         nn.Linear(config.hidden, config.dimensions), nn.Tanh())
            self.decoder = nn.Sequential(nn.Linear(config.dimensions, config.hidden), nn.Tanh(),
                                         nn.Linear(config.hidden, len(GENRES)))

    def forward(self, features):
        return self.decoder(self.encoder(features))


class GenreAutoencoder:
    """One input per train-observed movie, independent of interaction frequency."""
    def __init__(self, movies: tuple[Movie, ...], history: tuple[Rating, ...], config: EncoderConfig):
        catalogue = {m.movie_id: m for m in movies}
        self.item_ids = tuple(sorted({r.movie_id for r in history}))
        if not self.item_ids or len(catalogue) != len(movies) or not set(self.item_ids).issubset(catalogue):
            raise DataError("Encoder needs a unique catalogue and nonempty valid training history")
        self.features = genre_matrix(tuple(catalogue[i] for i in self.item_ids))
        self.config = config
        positives = self.features.sum(dim=0)
        ratio = (len(self.features)-positives)/positives.clamp_min(1)
        self.positive_weights = torch.where(positives > 0, ratio.clamp(max=config.positive_weight_cap),
                                            torch.ones_like(ratio))
        self.network = GenreNetwork(config)
        self.epochs = 0
        self._optimizer = None
        self._inference_only = False

    def train_until(self, epochs: int, on_epoch=None):
        if self._inference_only:
            raise DataError("Inference checkpoint cannot resume Adam; retrain from its seed")
        if type(epochs) is not int or not self.epochs < epochs <= 5000:
            raise DataError("Target encoder epochs must increase and be at most 5000")
        if self._optimizer is None:
            self._optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate,
                                                weight_decay=self.config.weight_decay)
        self.network.train()
        for epoch in range(self.epochs + 1, epochs + 1):
            self._optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(self.network(self.features), self.features,
                       pos_weight=self.positive_weights if self.config.loss_mode == "balanced" else None)
            if not torch.isfinite(loss):
                raise DataError("Non-finite genre reconstruction loss")
            loss.backward()
            self._optimizer.step()
            if not all(torch.isfinite(p).all() for p in self.network.parameters()):
                raise DataError("Non-finite genre encoder parameters")
            self.epochs = epoch
            if on_epoch:
                on_epoch(self, epoch)
        self.network.eval()

    @torch.inference_mode()
    def encode(self, movies: tuple[Movie, ...]) -> torch.Tensor:
        if self.epochs < 1:
            raise DataError("Train or load the genre encoder before inference")
        return self.network.encoder(genre_matrix(movies)).clone()

    @torch.inference_mode()
    def reconstruction(self) -> dict:
        logits = self.network(self.features)
        predicted = logits >= 0  # equivalent to sigmoid(logits) >= 0.5
        actual = self.features.bool()
        tp = int((predicted & actual).sum())
        predicted_count, positives = int(predicted.sum()), int(actual.sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / positives
        return {"bce": F.binary_cross_entropy_with_logits(logits, self.features).item(),
                "objective_bce": F.binary_cross_entropy_with_logits(logits, self.features,
                    pos_weight=self.positive_weights if self.config.loss_mode == "balanced" else None).item(),
                "positive_precision": precision, "positive_recall": recall,
                "positive_f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
                "bit_accuracy": (predicted == actual).float().mean().item(),
                "all_absent_bit_accuracy": 1-positives/self.features.numel(),
                "training_items": len(self.item_ids), "positive_genre_flags": positives,
                "scope": "training reconstruction diagnostic, not recommendation accuracy"}

    def save(self, path: Path, training_sha256: str, movies_sha256: str):
        if path.exists() or self.epochs < 1:
            raise DataError("Save needs a trained encoder and a new output path")
        write_json(path, {"schema_version": 1, "algorithm": "genre_autoencoder",
                          "checkpoint_kind": "inference_only", "genres": list(GENRES),
                          "config": asdict(self.config), "epochs": self.epochs,
                          "item_ids": list(self.item_ids), "training_sha256": training_sha256,
                          "movies_sha256": movies_sha256, "torch_version": torch.__version__,
                          "state": {k: v.tolist() for k, v in self.network.state_dict().items()}})

    @classmethod
    def load(cls, path, movies, history, training_sha256, movies_sha256):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if (raw.get("schema_version") != 1 or raw.get("algorithm") != "genre_autoencoder"
                or raw.get("genres") != list(GENRES) or raw.get("checkpoint_kind") != "inference_only"):
            raise DataError("Unsupported genre encoder format or feature ordering")
        if raw.get("training_sha256") != training_sha256 or raw.get("movies_sha256") != movies_sha256:
            raise DataError("Encoder does not match training data or catalogue")
        model = cls(movies, history, EncoderConfig(**raw["config"]))
        if raw["item_ids"] != list(model.item_ids):
            raise DataError("Encoder item mapping does not match training data")
        expected = model.network.state_dict()
        if set(raw["state"]) != set(expected):
            raise DataError("Unexpected encoder parameter names")
        state = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw["state"].items()}
        if any(state[k].shape != expected[k].shape or not torch.isfinite(state[k]).all() for k in state):
            raise DataError("Invalid encoder parameter shape or non-finite value")
        if type(raw["epochs"]) is not int or not 1 <= raw["epochs"] <= 5000:
            raise DataError("Invalid encoder epoch count")
        model.network.load_state_dict(state)
        model.network.eval()
        model.epochs = raw["epochs"]
        model._inference_only = True
        return model


class ContentRecommender(PopularityRecommender):
    score_meaning = "cosine similarity to a rating-weighted positive-history profile, not a probability"

    def __init__(self, movies, history, encoder: GenreAutoencoder | None = None):
        # Canonicalize absent genres so the 'unknown' identity ban also applies.
        normalized = tuple(Movie(m.movie_id, m.title, m.genres or ("unknown",)) for m in movies)
        super().__init__(normalized, history, allow_unknown_users=True)
        self.history = tuple(sorted(history, key=lambda r: (r.timestamp, r.user_id, r.movie_id)))
        self.encoder = encoder
        self.item_ids = tuple(sorted(self.counts))
        self.item_index = {m: i for i, m in enumerate(self.item_ids)}
        catalogue = tuple(self.movies[m] for m in self.item_ids)
        if encoder is not None and encoder.item_ids != self.item_ids:
            raise DataError("Content encoder catalogue does not match training history")
        if encoder is not None and not torch.equal(encoder.features, genre_matrix(catalogue)):
            raise DataError("Content metadata differs from the encoder training features")
        self.vectors = encoder.encode(catalogue) if encoder else genre_matrix(catalogue)
        self.algorithm = "content_autoencoder" if encoder else "content_raw_genres"
        self.explanation = ("Cosine similarity to learned genre profile from ratings >= 4" if encoder else
                            "Cosine similarity to raw genre profile from ratings >= 4")
        positive = defaultdict(list)
        for row in sorted(history, key=lambda r: (r.timestamp, r.user_id, r.movie_id)):
            if not 1 <= row.rating <= 5:
                raise DataError("Content history ratings must be in 1..5")
            if row.rating >= 4:
                positive[row.user_id].append(row)
        self.positive_counts = {u: len(rows) for u, rows in positive.items()}
        self.profiles = {u: weighted_profile(self.vectors[[self.item_index[r.movie_id] for r in rows]],
                                             torch.tensor([r.rating for r in rows], dtype=torch.float32))
                         for u, rows in positive.items()}

    def fallback_reason(self, user_id):
        if user_id not in self.seen:
            return "user_absent_from_training"
        if len(self.seen[user_id]) < 10:
            return "fewer_than_ten_training_ratings"
        if user_id not in self.profiles:
            return "no_positive_training_rating"
        if self.profiles[user_id].norm().item() <= EPS:
            return "zero_norm_content_profile"
        return None

    @torch.inference_mode()
    def scores(self, user_id):
        if self.fallback_reason(user_id):
            return dict(self.counts)
        return dict(zip(self.item_ids, cosine_scores(self.profiles[user_id], self.vectors).tolist()))

    def recommend(self, user_id, k=10, restrictions: Restrictions | None = None):
        result = super().recommend(user_id, k, restrictions)
        reason = self.fallback_reason(user_id)
        result.update({"fallback_reason": reason, "positive_history_count": self.positive_counts.get(user_id, 0),
                       "profile_weighting": "rating itself (4 or 5), weighted mean; no recency or session context",
                       "profile_dimensions": self.vectors.shape[1],
                       "encoder_seed": self.encoder.config.seed if self.encoder else None,
                       "encoder_epochs": self.encoder.epochs if self.encoder else None,
                       "unknown_genre_candidates": sum(self.movies[i].genres == ("unknown",) for i in self.item_ids),
                       "zero_vector_candidates": int((self.vectors.norm(dim=1) <= EPS).sum())})
        if reason:
            result["algorithm"] = "popularity_fallback"
            result["score_meaning"] = PopularityRecommender.score_meaning
            for row in result["recommendations"]:
                row["explanation"] = "Popularity fallback: " + reason
        if getattr(self,'discovery_trace',None):
            result['discovery_trace']=self.discovery_trace
            result['profile_weighting']='unit historical positive profile blended with unit train-only genre centroid; explicit bounded intent'
        return result
