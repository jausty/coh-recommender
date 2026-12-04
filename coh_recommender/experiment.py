"""Recorded grid selection on validation; final test labels are never opened."""

import json
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import torch

from .collaborative import MFConfig, MatrixFactorization
from .domain import DataError
from .evaluation import build_cohort, evaluate_ranking, load_validation, rmse
from .pipeline import digest, environment_record, load_training, source_digest, write_json
from .popularity import PopularityRecommender

SELECTION = "mean precision_at_10 desc, mean recall_at_10 desc, mean warm RMSE asc, factors asc, learning_rate asc, epochs asc"


def select_configuration(records: list[dict], seeds: list[int]) -> tuple[dict, list[dict]]:
    groups = defaultdict(list)
    for row in records:
        groups[(row["config"]["factors"], row["config"]["learning_rate"], row["epochs"])].append(row)
    summaries = []
    for (factors, rate, epochs), group in groups.items():
        if sorted(r["config"]["seed"] for r in group) != sorted(seeds):
            raise DataError("Every candidate must have exactly the same seed set")
        record = {"factors": factors, "learning_rate": rate, "epochs": epochs}
        for metric in ("precision_at_10", "recall_at_10", "warm_rmse", "catalogue_coverage"):
            values = [r[metric] for r in group]
            record[metric + "_mean"] = fmean(values)
            record[metric + "_seed_sd"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(record)
    if not summaries:
        raise DataError("No completed model configurations")
    summaries.sort(key=lambda r: (-r["precision_at_10_mean"], -r["recall_at_10_mean"],
                                 r["warm_rmse_mean"], r["factors"], r["learning_rate"], r["epochs"]))
    return summaries[0], summaries


def run_experiment(prepared: Path, output: Path, grid_path: Path, progress=print) -> dict:
    if output.resolve().is_relative_to(prepared.resolve()):
        raise DataError("Experiment output must be outside prepared data")
    if output.exists() and any(output.iterdir()):
        raise DataError("Experiment output is not empty; choose a new directory")
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    if grid.get("schema_version") != 1 or grid.get("selection") != SELECTION:
        raise DataError("Unsupported grid schema or selection policy")
    if not grid["seeds"] or len(set(grid["seeds"])) != len(grid["seeds"]) or grid["demo_seed"] not in grid["seeds"]:
        raise DataError("Use unique seeds and choose demo_seed from that list")
    checkpoints = grid["checkpoints"]
    if not checkpoints or checkpoints != sorted(set(checkpoints)) or any(type(n) is not int or not 1 <= n <= 1000 for n in checkpoints):
        raise DataError("Checkpoints must be unique increasing epochs in 1..1000")
    configs = [MFConfig(f, lr, grid["regularization"], grid["batch_size"], seed)
               for f, lr, seed in product(grid["factors"], grid["learning_rates"], grid["seeds"])]
    if not configs or len(set(configs)) != len(configs):
        raise DataError("Grid must contain nonempty unique configurations")
    movies, history, manifest = load_training(prepared)
    validation = load_validation(prepared, manifest)
    cohort = build_cohort(history, validation)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = {"grid": grid, "grid_sha256": digest(grid_path),
                "source_code_sha256": source_digest(), "environment": environment_record(),
                "torch_threads": 1, "device": "cpu", "deterministic_algorithms": True,
                "training_sha256": manifest["file_sha256"]["train.csv"],
                "validation_sha256": manifest["file_sha256"]["validation.csv"],
                "movies_sha256": manifest["file_sha256"]["movies.json"],
                "cohort": cohort.counts, "final_test_evaluated": False,
                "ranking_candidates": "all train-observed movies minus user's train history; no sampled negatives",
                "selection_scope": "MF configurations only; validation results are not final test evidence",
                "objective": "0.5 sum over observed batch of error^2 + lambda*(user/item factor norms^2 + user/item bias^2)",
                "regularization_semantics": "per-observation; SGD without momentum; fixed train mean; no rating clipping"}
    # Persist the search space and rule before any candidate is trained/evaluated.
    write_json(output / "protocol.json", protocol)
    baseline = evaluate_ranking(PopularityRecommender(movies, history), cohort)
    write_json(output / "popularity_validation.json", baseline)
    trials = []
    start = perf_counter()
    for config in configs:
        model = MatrixFactorization(movies, history, config)
        label = f"f{config.factors}_lr{config.learning_rate}_s{config.seed}"
        curve = []
        def record_epoch(current, epoch):
            curve.append({"epoch": epoch, "train_rmse": rmse(current.predict(history), history)})
            if epoch not in checkpoints:
                return
            ranking = evaluate_ranking(current, cohort)
            measured = {"config": asdict(config), "epochs": epoch,
                        "train_rmse": curve[-1]["train_rmse"],
                        "warm_rmse": rmse(current.predict(cohort.warm_ratings), cohort.warm_ratings),
                        **ranking}
            stem = f"{label}_e{epoch}"
            current.save(output / "models" / (stem + ".json"), protocol["training_sha256"], protocol["movies_sha256"])
            write_json(output / "metrics" / (stem + ".json"), measured)
            trials.append({k: v for k, v in measured.items() if k != "per_user"} | {"model": "models/" + stem + ".json"})
            progress(f"{stem}: P@10={ranking['precision_at_10']:.4f} Recall@10={ranking['recall_at_10']:.4f} RMSE={measured['warm_rmse']:.4f}")
        model.train_until(max(checkpoints), record_epoch)
        write_json(output / "curves" / (label + ".json"), curve)
    selected, summaries = select_configuration(trials, grid["seeds"])
    chosen = [r for r in trials if r["config"]["factors"] == selected["factors"] and
              r["config"]["learning_rate"] == selected["learning_rate"] and r["epochs"] == selected["epochs"]]
    demo = next(r for r in chosen if r["config"]["seed"] == grid["demo_seed"])
    report = {"protocol": protocol, "selected": selected, "configuration_summaries": summaries,
              "trials": trials, "selected_models": [r["model"] for r in chosen],
              "demo_model": demo["model"], "demo_seed_policy": "predeclared; not chosen by performance",
              "baseline": {k: v for k, v in baseline.items() if k != "per_user"},
              "elapsed_seconds": perf_counter() - start, "final_test_evaluated": False}
    report["selected_model_sha256"] = {p: digest(output / p) for p in report["selected_models"]}
    write_json(output / "report.json", report)
    return report
