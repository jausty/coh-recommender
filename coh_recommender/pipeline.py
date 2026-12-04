"""Deterministic preparation with checksummed artifacts and a train-only reader."""

import csv
import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .data import chronological_split, load_archive
from .domain import DataError, Movie, Rating

SCHEMA_VERSION = 1


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def source_digest() -> str:
    sha = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        sha.update(path.name.encode("utf-8"))
        sha.update(path.read_bytes())
    return sha.hexdigest()


def prepare(archive: Path, output: Path) -> dict:
    # Do not overwrite a frozen experiment or mix old and new partition files.
    if output.exists() and any(output.iterdir()):
        raise DataError("Output directory is not empty; choose a new preparation directory")
    movies, ratings, quality = load_archive(archive)
    split = chronological_split(ratings)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION, "project_version": __version__,
        "source_code_sha256": source_digest(), "python_version": platform.python_version(),
        "data_quality": quality,
        "split_policy": {
            "name": "global_chronological", "target_fractions": [.6, .2, .2],
            "ties": "keep complete timestamp groups; nearest cut; earlier cut wins a distance tie",
            "within_timestamp_order": ["user_id", "movie_id"], "random_seed": None,
        },
        "partitions": {}, "file_sha256": {},
        "final_test_evaluated": False,
    }
    for name in ("train", "validation", "test"):
        rows = getattr(split, name)
        path = output / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["user_id", "movie_id", "rating", "timestamp"])
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        manifest["partitions"][name] = {
            "ratings": len(rows), "users": len({r.user_id for r in rows}),
            "movies": len({r.movie_id for r in rows}),
            "fraction": len(rows) / len(ratings),
            "first_timestamp": rows[0].timestamp, "last_timestamp": rows[-1].timestamp,
            "first_utc": utc(rows[0].timestamp), "last_utc": utc(rows[-1].timestamp),
        }
        manifest["file_sha256"][path.name] = digest(path)
    path = output / "movies.json"
    write_json(path, [asdict(movie) for movie in movies])
    manifest["file_sha256"][path.name] = digest(path)
    write_json(output / "manifest.json", manifest)
    return manifest


def load_training(output: Path) -> tuple[tuple[Movie, ...], tuple[Rating, ...], dict]:
    """Only train.csv and item metadata are opened, never validation/test labels."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise DataError("Unsupported preparation manifest version")
    for name in ("train.csv", "movies.json"):
        if digest(output / name) != manifest["file_sha256"].get(name):
            raise DataError(f"Prepared file checksum mismatch: {name}")
    raw_movies = json.loads((output / "movies.json").read_text(encoding="utf-8"))
    movies = tuple(Movie(m["movie_id"], m["title"], tuple(m["genres"])) for m in raw_movies)
    with (output / "train.csv").open(encoding="utf-8", newline="") as handle:
        history = tuple(Rating(**{key: int(value) for key, value in row.items()})
                        for row in csv.DictReader(handle))
    if len(history) != manifest["partitions"]["train"]["ratings"]:
        raise DataError("Training row count differs from manifest")
    return movies, history, manifest


def environment_record() -> dict:
    dependencies = {}
    for name in ("torch", "numpy"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            pass
    return {"python": sys.version, "platform": platform.platform(),
            "project_version": __version__, "third_party_runtime_dependencies": dependencies}
