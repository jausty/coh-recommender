"""Validation-only hybrid weight search with frozen component checkpoints."""

from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import torch

from .collaborative import MatrixFactorization
from .content import ContentRecommender, GenreAutoencoder
from .domain import DataError
from .evaluation import build_cohort, evaluate_ranking, load_validation
from .hybrid import HybridRecommender
from .pipeline import digest, environment_record, load_training, source_digest, write_json
from .popularity import PopularityRecommender

SELECTION = "within variant: mean precision_at_10 desc, mean recall_at_10 desc, alpha desc"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1]/"artifacts/hybrid"


def select_hybrid_configuration(records, seeds):
    groups = defaultdict(list)
    for row in records:
        groups[(row["variant"], row["alpha"])].append(row)
    summaries = []
    for (variant, alpha), rows in groups.items():
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise DataError("Every hybrid configuration needs the same unique seed set")
        summary = {"variant": variant, "alpha": alpha}
        for key in ("precision_at_10", "recall_at_10", "catalogue_coverage"):
            values = [r[key] for r in rows]
            summary[key+"_mean"] = fmean(values)
            summary[key+"_seed_sd"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    if not summaries:
        raise DataError("No completed hybrid configurations")
    summaries.sort(key=lambda r: (r["variant"], -r["precision_at_10_mean"],
                                 -r["recall_at_10_mean"], -r["alpha"]))
    selected = {}
    for row in summaries:
        selected.setdefault(row["variant"], row)
    return selected, summaries


def _selected_components(run, model_type, movies, history, manifest, seeds, cohort):
    report = json.loads((run/"report.json").read_text(encoding="utf-8"))
    for key, name in (("training_sha256", "train.csv"), ("movies_sha256", "movies.json"),
                      ("validation_sha256", "validation.csv")):
        if report["protocol"][key] != manifest["file_sha256"][name]:
            raise DataError("Component experiment used different input data")
    if report["protocol"]["cohort"] != cohort.counts:
        raise DataError("Component experiment used a different validation cohort")
    result = {}
    for relative in report["selected_models"]:
        path = (run/relative).resolve()
        if digest(path) != report["selected_model_sha256"][relative]:
            raise DataError("Frozen component checksum mismatch")
        model = model_type.load(path, movies, history, manifest["file_sha256"]["train.csv"],
                                manifest["file_sha256"]["movies.json"])
        if model.config.seed in result:
            raise DataError("Duplicate seed in selected components")
        result[model.config.seed] = (model, path)
    if sorted(result) != sorted(seeds):
        raise DataError("Frozen components must match the hybrid seed set")
    return result


def _reference(path, directory):
    try:
        return os.path.relpath(path.resolve(), directory.resolve())
    except ValueError:  # Windows references across C: and E: need absolute paths.
        return str(path.resolve())


def save_hybrid_recipe(path, model, mf_path, encoder_path, manifest):
    if path.exists():
        raise DataError("Hybrid recipe already exists")
    recipe = {"schema_version": 1, "algorithm": "hybrid", "alpha": model.alpha,
              "variant": "learned" if model.content.encoder else "raw",
              "seed": model.collaborative.config.seed,
              "training_sha256": manifest["file_sha256"]["train.csv"],
              "movies_sha256": manifest["file_sha256"]["movies.json"],
              "mf": {"path": _reference(mf_path, path.parent), "sha256": digest(mf_path)},
              "encoder": ({"path": _reference(encoder_path, path.parent), "sha256": digest(encoder_path)}
                          if encoder_path else None)}
    write_json(path, recipe)


def load_hybrid_recipe(path, movies, history, manifest):
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if (recipe.get("schema_version") != 1 or recipe.get("algorithm") != "hybrid" or
            recipe.get("variant") not in ("raw", "learned") or
            (recipe["variant"] == "learned") != bool(recipe.get("encoder"))):
        raise DataError("Unsupported hybrid recipe")
    hashes = manifest["file_sha256"]
    if recipe["training_sha256"] != hashes["train.csv"] or recipe["movies_sha256"] != hashes["movies.json"]:
        raise DataError("Hybrid recipe does not match prepared data")
    loaded = {}
    for name, cls in (("mf", MatrixFactorization), ("encoder", GenreAutoencoder)):
        reference = recipe.get(name)
        if reference:
            source = path.parent / reference["path"]
            if digest(source) != reference["sha256"]:
                raise DataError("Hybrid component checksum mismatch")
            loaded[name] = cls.load(source, movies, history, hashes["train.csv"], hashes["movies.json"])
            if loaded[name].config.seed != recipe["seed"]:
                raise DataError("Hybrid component seeds must match recipe")
    return HybridRecommender(loaded["mf"], ContentRecommender(movies, history, loaded.get("encoder")),
                             recipe["alpha"])


def run_hybrid_experiment(prepared, output, grid_path, mf_run, content_run, progress=print):
    if output.resolve().is_relative_to(prepared.resolve()):
        raise DataError("Hybrid output must be outside prepared data")
    if output.exists() and any(output.iterdir()):
        raise DataError("Hybrid output is not empty; choose a new directory")
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    seeds, alphas = grid["seeds"], grid["alphas"]
    if (not seeds or len(set(seeds)) != len(seeds) or grid["demo_seed"] not in seeds or
            any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
        raise DataError("Hybrid grid needs unique valid seeds including demo seed")
    if (not alphas or alphas != sorted(set(alphas)) or 0 not in alphas or 1 not in alphas or
            any(type(a) not in (int, float) or not math.isfinite(a) or not 0 <= a <= 1 for a in alphas)):
        raise DataError("Hybrid alphas must increase uniquely in [0, 1] including both endpoints")
    if (grid.get("variants") != ["learned", "raw"] or grid.get("primary_variant") != "learned"
            or grid.get("candidate_limit") != 100):
        raise DataError("Hybrid experiment requires learned primary and raw diagnostic with top 100")
    movies, history, manifest = load_training(prepared)
    cohort = build_cohort(history, load_validation(prepared, manifest))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mf = _selected_components(mf_run, MatrixFactorization, movies, history, manifest, seeds, cohort)
    enc = _selected_components(content_run, GenreAutoencoder, movies, history, manifest, seeds, cohort)
    protocol = {"grid": grid, "grid_sha256": digest(grid_path), "selection": SELECTION,
                "source_code_sha256": source_digest(), "environment": environment_record(),
                "device": "cpu", "torch_threads": 1, "deterministic_algorithms": True,
                "training_sha256": manifest["file_sha256"]["train.csv"],
                "validation_sha256": manifest["file_sha256"]["validation.csv"],
                "movies_sha256": manifest["file_sha256"]["movies.json"], "cohort": cohort.counts,
                "normalization": "per request min-max over all eligible candidates; exact constants=0.5",
                "context": "historical positive ratings only; no session or discovery intent",
                "candidate_policy": "complete observed catalogue minus seen/banned; top 100 after blending",
                "frozen_components": {name: {str(s): {"path": str(p), "sha256": digest(p)}
                                             for s, (_, p) in collection.items()}
                                      for name, collection in (("mf", mf), ("encoder", enc))},
                "component_reports_sha256": {"mf": digest(mf_run/"report.json"),
                                              "content": digest(content_run/"report.json")},
                "fallback": "popularity if any active component is unavailable; ignore zero-weight component",
                "new_training_runs": 0, "daemon_applied": False, "final_test_evaluated": False}
    # This protocol and grid are written before new validation results are computed.
    write_json(output/"protocol.json", protocol)
    popularity = evaluate_ranking(PopularityRecommender(movies, history), cohort)
    write_json(output/"popularity_validation.json", popularity)
    records = []
    start = perf_counter()
    for variant in grid["variants"]:
        for seed in seeds:
            content = ContentRecommender(movies, history, enc[seed][0] if variant == "learned" else None)
            for alpha in alphas:
                model = HybridRecommender(mf[seed][0], content, alpha)
                result = evaluate_ranking(model, cohort)
                label = f"{variant}_a{alpha:g}_s{seed}"
                record = {"variant": variant, "alpha": alpha, "seed": seed, **result}
                write_json(output/"metrics"/(label+".json"), record)
                records.append({k: v for k, v in record.items() if k != "per_user"})
                progress(f"{label}: P@10={result['precision_at_10']:.4f} Recall@10={result['recall_at_10']:.4f}")
    selected, summaries = select_hybrid_configuration(records, seeds)
    recipes = {}
    for variant, choice in selected.items():
        recipes[variant] = {}
        for seed in seeds:
            encoder_path = enc[seed][1] if variant == "learned" else None
            content = ContentRecommender(movies, history, enc[seed][0] if encoder_path else None)
            model = HybridRecommender(mf[seed][0], content, choice["alpha"])
            relative = f"recipes/{variant}_s{seed}.json"
            save_hybrid_recipe(output/relative, model, mf[seed][1], encoder_path, manifest)
            recipes[variant][str(seed)] = relative
    report = {"protocol": protocol, "selected": selected, "configuration_summaries": summaries,
              "trials": records, "recipes": recipes,
              "demo_recipe": recipes["learned"][str(grid["demo_seed"])],
              "elapsed_seconds": perf_counter()-start,
              "popularity": {k: v for k, v in popularity.items() if k != "per_user"},
              "final_test_evaluated": False}
    write_json(output/"report.json", report)
    return report
