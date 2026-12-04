"""Command-line entry point for locally reproducible recommendation experiments."""

import argparse
import json
import sys
from pathlib import Path

from .domain import DataError, Restrictions
from .pipeline import environment_record, load_training, prepare, write_json
from .popularity import PopularityRecommender


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="COH movie recommender")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Validate and split the official MovieLens archive")
    prep.add_argument("--archive", type=Path, default=Path("data/raw/ml-100k.zip"))
    prep.add_argument("--output", type=Path, default=Path("data/processed/stage1"))
    rec = commands.add_parser("recommend", help="Rank only from training history")
    rec.add_argument("--prepared", type=Path, default=Path("data/processed/stage1"))
    rec.add_argument("--user", type=int, required=True)
    rec.add_argument("--k", type=int, default=10)
    rec.add_argument("--ban-movie", type=int, action="append", default=[])
    rec.add_argument("--ban-genre", action="append", default=[])
    rec.add_argument("--output", type=Path, help="Optional local JSON result")
    rec.add_argument("--model", type=Path, help="Saved MF JSON; omit for popularity")
    rec.add_argument("--content", choices=("raw", "learned"), help="Use genre content scores")
    rec.add_argument("--encoder", type=Path, help="Trained genre autoencoder JSON for --content learned")
    rec.add_argument("--hybrid", type=Path, help="Frozen hybrid recipe from weight validation")
    rec.add_argument("--daemon", type=Path, help="Frozen diversity daemon recipe, including hybrid reference")
    rec.add_argument("--daemon-off", action="store_true", help="Disable correction with the same daemon recipe")
    rec.add_argument("--simulate-abandons", type=int, choices=range(4), default=0,
                     help="Simulate zero to three consecutive abandon events for demonstration")
    train = commands.add_parser("train-mf", help="Run the validation-only MF grid on CPU")
    train.add_argument("--prepared", type=Path, default=Path("data/processed/stage1"))
    train.add_argument("--output", type=Path, default=Path("artifacts/stage2"))
    train.add_argument("--grid", type=Path, default=Path("configs/stage2_grid.json"))
    content = commands.add_parser("train-content", help="Compare raw genres and learned encoders on validation")
    content.add_argument("--prepared", type=Path, default=Path("data/processed/stage1"))
    content.add_argument("--output", type=Path, default=Path("artifacts/stage3_balanced"))
    content.add_argument("--grid", type=Path, default=Path("configs/stage3_balanced_grid.json"))
    hybrid = commands.add_parser("tune-hybrid", help="Validate hybrid weights using frozen components")
    hybrid.add_argument("--prepared", type=Path, default=Path("data/processed/stage1"))
    hybrid.add_argument("--output", type=Path,
                        default=Path("artifacts/hybrid"))
    hybrid.add_argument("--grid", type=Path, default=Path("configs/stage4_grid.json"))
    hybrid.add_argument("--mf-run", type=Path, default=Path("artifacts/stage2"))
    hybrid.add_argument("--content-run", type=Path, default=Path("artifacts/stage3_balanced"))
    daemon = commands.add_parser("tune-daemon", help="Paired validation of diversity thresholds and MMR weights")
    daemon.add_argument("--prepared", type=Path, default=Path("data/processed/stage1"))
    daemon.add_argument("--output", type=Path,
                        default=Path("artifacts/daemon"))
    daemon.add_argument("--grid", type=Path, default=Path("configs/stage5_grid.json"))
    daemon.add_argument("--hybrid-run", type=Path,
                        default=Path("artifacts/hybrid"))
    compare=commands.add_parser('demo-compare',help='Use the same comparison service as the local interface')
    compare.add_argument('--user',type=int,required=True)
    compare.add_argument('--method',choices=('hybrid','collaborative','content','popularity'),default='hybrid')
    compare.add_argument('--variant',choices=('learned','raw'),default='learned')
    compare.add_argument('--k',type=int,default=10)
    compare.add_argument('--ban-movie',type=int,action='append',default=[])
    compare.add_argument('--ban-genre',action='append',default=[])
    compare.add_argument('--intent-genre')
    compare.add_argument('--intent-strength',type=float,default=.25)
    compare.add_argument('--daemon-off',action='store_true')
    compare.add_argument('--simulate-abandons',type=int,choices=range(4),default=0)
    compare.add_argument('--prepared',type=Path,default=Path('data/processed/stage1'))
    compare.add_argument('--run',type=Path,default=Path('artifacts/daemon'))
    compare.add_argument('--output',type=Path)
    commands.add_parser("environment", help="Print the runtime used by the prototype")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.archive, args.output)
        elif args.command == "train-mf":
            from .experiment import run_experiment
            result = run_experiment(args.prepared, args.output, args.grid,
                                    progress=lambda message: print(message, file=sys.stderr, flush=True))
            result = {"report": str(args.output / "report.json"), "selected": result["selected"],
                      "demo_model": str(args.output / result["demo_model"]), "final_test_evaluated": False}
        elif args.command == "train-content":
            from .content_experiment import run_content_experiment
            result = run_content_experiment(args.prepared, args.output, args.grid,
                                           progress=lambda message: print(message, file=sys.stderr, flush=True))
            result = {"report": str(args.output / "report.json"), "selected": result["selected"],
                      "demo_encoder": str(args.output / result["demo_model"]), "final_test_evaluated": False}
        elif args.command == "tune-hybrid":
            from .hybrid_experiment import run_hybrid_experiment
            result = run_hybrid_experiment(args.prepared, args.output, args.grid, args.mf_run,
                                           args.content_run,
                                           progress=lambda message: print(message, file=sys.stderr, flush=True))
            result = {"report": str(args.output / "report.json"), "selected": result["selected"],
                      "demo_recipe": str(args.output / result["demo_recipe"]), "final_test_evaluated": False}
        elif args.command == "tune-daemon":
            from .daemon_experiment import run_daemon_experiment
            result = run_daemon_experiment(args.prepared,args.output,args.grid,args.hybrid_run,
                                          progress=lambda message: print(message,file=sys.stderr,flush=True))
            result = {"report":str(args.output/"report.json"),"selected":result["selected"],
                      "demo_recipe":str(args.output/result["demo_recipe"]),"final_test_evaluated":False}
        elif args.command == 'demo-compare':
            from .context import DiscoveryIntent
            from .daemon_experiment import daemon_input_paths
            from .service import DemoController,RecommendationRequest,RecommendationService
            service=RecommendationService(args.prepared,args.run)
            controller=DemoController(service)
            for _ in range(args.simulate_abandons): controller.event(args.user,'abandon')
            controller.generate(RecommendationRequest(args.user,args.method,args.variant,args.k,
                Restrictions(frozenset(args.ban_movie),frozenset(args.ban_genre)),
                DiscoveryIntent(args.intent_genre,args.intent_strength),not args.daemon_off))
            result=json.loads(controller.export(args.user))
            if args.output:
                seed=str(service.report['protocol']['grid']['demo_seed'])
                protected=daemon_input_paths(args.run/service.report['recipes'][args.variant][seed])
                target=args.output.resolve()
                if (target.is_relative_to(args.prepared.resolve()) or target.is_relative_to(args.run.resolve())
                        or target in protected):
                    raise DataError('Comparison output must not overwrite prepared data, recipes or models')
                write_json(args.output,result)
        elif args.command == "recommend":
            if args.daemon and (args.hybrid or args.model or args.content or args.encoder):
                raise DataError("--daemon cannot be combined with component or hybrid mode arguments")
            if (args.daemon_off or args.simulate_abandons) and not args.daemon:
                raise DataError("Daemon controls require --daemon")
            if args.hybrid and (args.model or args.content or args.encoder):
                raise DataError("--hybrid cannot be combined with component mode arguments")
            if args.model and (args.content or args.encoder):
                raise DataError("Choose either collaborative model or content, not both")
            if (args.content == "learned") != bool(args.encoder):
                raise DataError("--content learned requires --encoder; other modes do not use it")
            movies, history, manifest = load_training(args.prepared)
            if args.daemon:
                from dataclasses import replace
                from .daemon import SessionState
                from .daemon_experiment import load_daemon_recipe
                model = load_daemon_recipe(args.daemon,movies,history,manifest)
                if args.daemon_off:
                    model.daemon.config = replace(model.daemon.config,enabled=False)
            elif args.hybrid:
                from .hybrid_experiment import load_hybrid_recipe
                model = load_hybrid_recipe(args.hybrid, movies, history, manifest)
            elif args.content:
                from .content import ContentRecommender, GenreAutoencoder
                encoder = (GenreAutoencoder.load(args.encoder, movies, history,
                           manifest["file_sha256"]["train.csv"], manifest["file_sha256"]["movies.json"])
                           if args.encoder else None)
                model = ContentRecommender(movies, history, encoder)
            elif args.model:
                from .collaborative import MatrixFactorization
                model = MatrixFactorization.load(args.model, movies, history,
                                                manifest["file_sha256"]["train.csv"],
                                                manifest["file_sha256"]["movies.json"])
            else:
                model = PopularityRecommender(movies, history)
            restrictions = Restrictions(frozenset(args.ban_movie), frozenset(args.ban_genre))
            if args.daemon and args.simulate_abandons:
                session = SessionState(args.user)
                for _ in range(args.simulate_abandons): session.event('abandon')
                result = model.recommend(args.user,args.k,restrictions,session)
            else:
                result = model.recommend(args.user,args.k,restrictions)
            result["source_archive_sha256"] = manifest["data_quality"]["archive_sha256"]
            result["training_file_sha256"] = manifest["file_sha256"]["train.csv"]
            if args.output:
                # A result must not overwrite an input partition or manifest.
                if args.output.resolve().is_relative_to(args.prepared.resolve()):
                    raise DataError("Recommendation output must be outside the prepared data directory")
                if args.model and args.output.resolve() == args.model.resolve():
                    raise DataError("Recommendation output must not overwrite the model")
                if args.encoder and args.output.resolve() == args.encoder.resolve():
                    raise DataError("Recommendation output must not overwrite the encoder")
                if args.hybrid:
                    recipe = json.loads(args.hybrid.read_text(encoding="utf-8"))
                    inputs = [args.hybrid.resolve()] + [
                        (args.hybrid.parent / recipe[key]["path"]).resolve()
                        for key in ("mf", "encoder") if recipe.get(key)]
                    if args.output.resolve() in inputs:
                        raise DataError("Recommendation output must not overwrite hybrid recipe or components")
                if args.daemon:
                    from .daemon_experiment import daemon_input_paths
                    if args.output.resolve() in daemon_input_paths(args.daemon):
                        raise DataError("Recommendation output must not overwrite daemon inputs")
                write_json(args.output, result)
        else:
            result = environment_record()
    except (DataError, OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 0
