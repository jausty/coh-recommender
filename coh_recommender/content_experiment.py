"""Predeclared validation search comparing raw and learned genre representations."""

from collections import defaultdict
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import torch

from .content import ContentRecommender, EncoderConfig, GenreAutoencoder
from .domain import DataError, GENRES
from .evaluation import build_cohort, evaluate_ranking, load_validation
from .pipeline import digest, environment_record, load_training, source_digest, write_json
from .popularity import PopularityRecommender

SELECTION = "mean precision_at_10 desc, mean recall_at_10 desc, dimensions asc, learning_rate asc, epochs asc"


def select_content_configuration(records, seeds):
    groups = defaultdict(list)
    for row in records:
        groups[(row["config"]["dimensions"], row["config"]["learning_rate"], row["epochs"])].append(row)
    summaries = []
    for (dimensions, rate, epochs), rows in groups.items():
        if sorted(r["config"]["seed"] for r in rows) != sorted(seeds):
            raise DataError("Every encoder configuration must have the same unique seed set")
        summary = {"dimensions": dimensions, "learning_rate": rate, "epochs": epochs}
        for metric in ("precision_at_10", "recall_at_10", "catalogue_coverage", "reconstruction_bce"):
            values = [r[metric] for r in rows]
            summary[metric+"_mean"] = fmean(values)
            summary[metric+"_seed_sd"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    if not summaries:
        raise DataError("No completed encoder candidates")
    summaries.sort(key=lambda r: (-r["precision_at_10_mean"], -r["recall_at_10_mean"],
                                 r["dimensions"], r["learning_rate"], r["epochs"]))
    return summaries[0], summaries


def content_diagnostics(model, cohort):
    unique_scores, top_patterns = [], []
    for user in sorted(cohort.positives):
        scores = model.scores(user)
        eligible = [i for i in scores if i not in model.seen[user]]
        unique_scores.append(len({scores[i] for i in eligible}))
        ranked = sorted(eligible, key=lambda i: (-scores[i], i))[:10]
        top_patterns.append(len({tuple(sorted(model.movies[i].genres)) for i in ranked}))
    return {"mean_unique_candidate_scores": fmean(unique_scores),
            "mean_distinct_genre_patterns_in_top10": fmean(top_patterns),
            "interpretation": "representation/tie diagnostic, not the daemon's pairwise diversity metric"}


def run_content_experiment(prepared: Path, output: Path, grid_path: Path, progress=print):
    if output.resolve().is_relative_to(prepared.resolve()):
        raise DataError("Experiment output must be outside prepared data")
    if output.exists() and any(output.iterdir()):
        raise DataError("Experiment output is not empty; choose a new directory")
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    if grid.get("schema_version") != 1 or grid.get("selection") != SELECTION:
        raise DataError("Unsupported content grid or selection policy")
    seeds, checkpoints = grid["seeds"], grid["checkpoints"]
    if not seeds or len(set(seeds)) != len(seeds) or grid["demo_seed"] not in seeds:
        raise DataError("Content grid requires unique seeds including the demo seed")
    if not checkpoints or checkpoints != sorted(set(checkpoints)) or any(type(e) is not int or not 1 <= e <= 5000 for e in checkpoints):
        raise DataError("Encoder checkpoints must be unique increasing epochs in 1..5000")
    configs = [EncoderConfig(d, grid["hidden"], lr, grid["weight_decay"], seed,
                             grid.get("loss_mode", "unweighted"), grid.get("positive_weight_cap", 20.0))
               for d, lr, seed in product(grid["dimensions"], grid["learning_rates"], seeds)]
    if not configs or len(set(configs)) != len(configs):
        raise DataError("Content grid requires unique nonempty configurations")
    movies, history, manifest = load_training(prepared)
    validation = load_validation(prepared, manifest)
    cohort = build_cohort(history, validation)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = ContentRecommender(movies, history)
    protocol = {"grid": grid, "grid_sha256": digest(grid_path), "source_code_sha256": source_digest(),
                "environment": environment_record(), "device": "cpu", "torch_threads": 1,
                "deterministic_algorithms": True, "training_sha256": manifest["file_sha256"]["train.csv"],
                "validation_sha256": manifest["file_sha256"]["validation.csv"],
                "movies_sha256": manifest["file_sha256"]["movies.json"], "cohort": cohort.counts,
                "genres": list(GENRES), "training_catalogue_size": len(raw.item_ids),
                "unique_genre_patterns": len({tuple(sorted(raw.movies[i].genres)) for i in raw.item_ids}),
                "architecture": "19 -> hidden tanh -> dimensions tanh -> hidden tanh -> 19 logits",
                "objective": grid.get("loss_mode", "unweighted") + " BCEWithLogits mean over train-observed items and 19 flags",
                "positive_weight_policy": "balanced mode only: train negatives/positives per genre, capped; absent genre weight=1",
                "positive_weight_cap": grid.get("positive_weight_cap", 20.0),
                "training": "one full-catalogue batch per epoch; each movie once; Adam, coupled L2 weight_decay",
                "profile": "weighted mean of unnormalized item vectors for ratings >= 4; weight = rating",
                "context_policy": "none; no recency, discovery genre or simulated session context",
                "candidate_policy": "complete train-observed catalogue minus seen movies; same identity bans",
                "tie_break": "movie_id ascending", "ranking_metric_selection": SELECTION,
                "reconstruction_scope": "training diagnostic; not a held-out recommendation metric",
                "final_test_evaluated": False}
    # Freeze policy and search space before observing new validation results.
    write_json(output / "protocol.json", protocol)
    raw_result = evaluate_ranking(raw, cohort)
    raw_result["diagnostics"] = content_diagnostics(raw, cohort)
    popularity = evaluate_ranking(PopularityRecommender(movies, history), cohort)
    write_json(output / "raw_genres_validation.json", raw_result)
    write_json(output / "popularity_validation.json", popularity)
    records = []
    start = perf_counter()
    for config in configs:
        encoder = GenreAutoencoder(movies, history, config)
        if "positive_weights" not in protocol:
            protocol["positive_weights"] = dict(zip(GENRES, encoder.positive_weights.tolist()))
            write_json(output / "protocol.json", protocol)
        label = f"d{config.dimensions}_lr{config.learning_rate}_s{config.seed}"
        curve = [{"epoch": 0, **encoder.reconstruction()}]
        def on_epoch(current, epoch):
            reconstruction = current.reconstruction()
            curve.append({"epoch": epoch, **reconstruction})
            if epoch not in checkpoints:
                return
            model = ContentRecommender(movies, history, current)
            result = evaluate_ranking(model, cohort)
            stem = f"{label}_e{epoch}"
            measured = {"config": asdict(config), "epochs": epoch, **result,
                        "reconstruction_bce": reconstruction["bce"], "reconstruction": reconstruction,
                        "diagnostics": content_diagnostics(model, cohort), "model": "models/" + stem + ".json"}
            current.save(output / measured["model"], protocol["training_sha256"], protocol["movies_sha256"])
            write_json(output / "metrics" / (stem + ".json"), measured)
            records.append({k: v for k, v in measured.items() if k != "per_user"})
            progress(f"{stem}: P@10={result['precision_at_10']:.4f} Recall@10={result['recall_at_10']:.4f} genre BCE={reconstruction['bce']:.4f}")
        encoder.train_until(max(checkpoints), on_epoch)
        write_json(output / "curves" / (label + ".json"), curve)
    selected, summaries = select_content_configuration(records, seeds)
    chosen = [r for r in records if r["config"]["dimensions"] == selected["dimensions"] and
              r["config"]["learning_rate"] == selected["learning_rate"] and r["epochs"] == selected["epochs"]]
    demo = next(r for r in chosen if r["config"]["seed"] == grid["demo_seed"])
    report = {"protocol": protocol, "selected": selected, "configuration_summaries": summaries,
              "trials": records, "selected_models": [r["model"] for r in chosen],
              "demo_model": demo["model"], "elapsed_seconds": perf_counter()-start,
              "raw_genres": {k: v for k, v in raw_result.items() if k != "per_user"},
              "popularity": {k: v for k, v in popularity.items() if k != "per_user"},
              "final_test_evaluated": False}
    report["selected_model_sha256"] = {p: digest(output / p) for p in report["selected_models"]}
    write_json(output / "report.json", report)
    return report
