"""Biased matrix factorization on observed ratings using CPU mini-batch SGD."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .domain import DataError, Movie, Rating, Restrictions
from .pipeline import write_json
from .popularity import PopularityRecommender


@dataclass(frozen=True)
class MFConfig:
    factors: int = 16
    learning_rate: float = 0.01
    regularization: float = 0.02
    batch_size: int = 256
    seed: int = 42

    def __post_init__(self):
        if type(self.factors) is not int or not 1 <= self.factors <= 256:
            raise DataError("factors must be an integer in 1..256")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 4096:
            raise DataError("batch_size must be an integer in 1..4096")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise DataError("seed must be an integer in 0..2**32-1")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 0.1:
            raise DataError("learning_rate must be finite and in (0, 0.1]")
        if not math.isfinite(self.regularization) or not 0 <= self.regularization <= 1:
            raise DataError("regularization must be finite and in [0, 1]")


class FactorNetwork(nn.Module):
    def __init__(self, users: int, items: int, factors: int, mean: float, seed: int):
        super().__init__()
        # Preserve the caller's RNG; use an explicit local initialization stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.user_factors = nn.Embedding(users, factors)
            self.item_factors = nn.Embedding(items, factors)
            self.user_bias = nn.Embedding(users, 1)
            self.item_bias = nn.Embedding(items, 1)
            nn.init.normal_(self.user_factors.weight, std=0.1)
            nn.init.normal_(self.item_factors.weight, std=0.1)
            nn.init.zeros_(self.user_bias.weight)
            nn.init.zeros_(self.item_bias.weight)
        self.register_buffer("global_mean", torch.tensor(mean, dtype=torch.float32))

    def forward(self, users, items):
        return (self.global_mean + self.user_bias(users).squeeze(-1) +
                self.item_bias(items).squeeze(-1) +
                (self.user_factors(users) * self.item_factors(items)).sum(-1))

    def loss(self, users, items, targets, regularization):
        error = self(users, items) - targets
        penalty = (self.user_factors(users).square().sum(-1) +
                   self.item_factors(items).square().sum(-1) +
                   self.user_bias(users).square().squeeze(-1) +
                   self.item_bias(items).square().squeeze(-1))
        # Sum (not mean): the recorded learning rate is a per-interaction step.
        # Repeated IDs accumulate gradients. Regularization is per observation.
        return 0.5 * (error.square() + regularization * penalty).sum()


class MatrixFactorization(PopularityRecommender):
    algorithm = "matrix_factorization"
    explanation = "Global mean + user bias + movie bias + learned vector dot product"
    score_meaning = "unclipped predicted rating used for ranking, not a probability"

    def __init__(self, movies: tuple[Movie, ...], history: tuple[Rating, ...], config: MFConfig):
        super().__init__(movies, history, allow_unknown_users=True)
        self.config = config
        self.history = tuple(sorted(history, key=lambda r: (r.timestamp, r.user_id, r.movie_id)))
        if any(not 1 <= row.rating <= 5 for row in self.history):
            raise DataError("MF training ratings must be in 1..5")
        self.user_ids = tuple(sorted(self.seen))
        self.item_ids = tuple(sorted(self.counts))
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.item_index = {m: i for i, m in enumerate(self.item_ids)}
        self.positive_users = frozenset(r.user_id for r in history if r.rating >= 4)
        self.network = FactorNetwork(len(self.user_ids), len(self.item_ids), config.factors,
                                     sum(r.rating for r in history) / len(history), config.seed)
        self.epochs = 0

    def train_until(self, epochs: int, on_epoch=None):
        if type(epochs) is not int or not self.epochs < epochs <= 1000:
            raise DataError("Target epochs must increase and be at most 1000")
        users = torch.tensor([self.user_index[r.user_id] for r in self.history])
        items = torch.tensor([self.item_index[r.movie_id] for r in self.history])
        targets = torch.tensor([r.rating for r in self.history], dtype=torch.float32)
        optimizer = torch.optim.SGD(self.network.parameters(), lr=self.config.learning_rate)
        for epoch in range(self.epochs + 1, epochs + 1):
            generator = torch.Generator().manual_seed(self.config.seed + epoch)
            order = torch.randperm(len(targets), generator=generator)
            self.network.train()
            for start in range(0, len(order), self.config.batch_size):
                batch = order[start:start + self.config.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = self.network.loss(users[batch], items[batch], targets[batch],
                                         self.config.regularization)
                if not torch.isfinite(loss):
                    raise DataError("Non-finite training loss; stop this configuration")
                loss.backward()
                optimizer.step()
            self.epochs = epoch
            if not all(torch.isfinite(p).all() for p in self.network.parameters()):
                raise DataError("Non-finite model parameters")
            if on_epoch:
                on_epoch(self, epoch)
        self.network.eval()

    def fallback_reason(self, user_id: int) -> str | None:
        if user_id not in self.seen:
            return "user_absent_from_training"
        if len(self.seen[user_id]) < 10:
            return "fewer_than_ten_training_ratings"
        if user_id not in self.positive_users:
            return "no_positive_training_rating"
        return None

    @torch.inference_mode()
    def scores(self, user_id: int) -> dict[int, float]:
        if self.fallback_reason(user_id):
            return dict(self.counts)
        if self.epochs == 0:
            raise DataError("Train or load the collaborative model before recommendation")
        users = torch.full((len(self.item_ids),), self.user_index[user_id], dtype=torch.long)
        values = self.network(users, torch.arange(len(self.item_ids))).tolist()
        return dict(zip(self.item_ids, values))

    @torch.inference_mode()
    def predict(self, rows: tuple[Rating, ...]) -> list[float]:
        if any(r.user_id not in self.user_index or r.movie_id not in self.item_index for r in rows):
            raise DataError("Rating prediction requires trained user and movie IDs")
        users = torch.tensor([self.user_index[r.user_id] for r in rows], dtype=torch.long)
        items = torch.tensor([self.item_index[r.movie_id] for r in rows], dtype=torch.long)
        return self.network(users, items).tolist()

    def recommend(self, user_id: int, k: int = 10, restrictions: Restrictions | None = None) -> dict:
        result = super().recommend(user_id, k, restrictions)
        reason = self.fallback_reason(user_id)
        result.update({"trained_epochs": self.epochs, "seed": self.config.seed,
                       "fallback_reason": reason})
        if reason:
            result["algorithm"] = "popularity_fallback"
            result["score_meaning"] = PopularityRecommender.score_meaning
            for row in result["recommendations"]:
                row["explanation"] = "Popularity fallback: " + reason
        return result

    def save(self, path: Path, training_sha256: str, movies_sha256: str):
        if path.exists():
            raise DataError("Model file already exists; choose a new path")
        if self.epochs < 1:
            raise DataError("Cannot save an untrained model")
        write_json(path, {"schema_version": 1, "algorithm": self.algorithm,
                          "config": asdict(self.config), "epochs": self.epochs,
                          "training_sha256": training_sha256, "movies_sha256": movies_sha256,
                          "user_ids": self.user_ids, "item_ids": self.item_ids,
                          "torch_version": torch.__version__,
                          "state": {k: v.tolist() for k, v in self.network.state_dict().items()}})

    @classmethod
    def load(cls, path: Path, movies, history, training_sha256: str, movies_sha256: str):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != 1 or raw.get("algorithm") != cls.algorithm:
            raise DataError("Unsupported collaborative model format")
        if raw.get("training_sha256") != training_sha256 or raw.get("movies_sha256") != movies_sha256:
            raise DataError("Model does not match prepared training data or catalogue")
        model = cls(movies, history, MFConfig(**raw["config"]))
        if raw["user_ids"] != list(model.user_ids) or raw["item_ids"] != list(model.item_ids):
            raise DataError("Model ID mapping does not match training data")
        expected = model.network.state_dict()
        if set(raw["state"]) != set(expected):
            raise DataError("Unexpected model parameter names")
        state = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw["state"].items()}
        if any(state[k].shape != expected[k].shape or not torch.isfinite(state[k]).all() for k in state):
            raise DataError("Invalid model parameter shape or non-finite value")
        if type(raw["epochs"]) is not int or not 1 <= raw["epochs"] <= 1000:
            raise DataError("Invalid trained epoch count")
        model.network.load_state_dict(state)
        model.network.eval()
        model.epochs = raw["epochs"]
        return model
