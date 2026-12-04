"""Paired validation of one-pass diversity corrections on frozen hybrid snapshots."""
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import torch

from .daemon import DaemonConfig, DaemonRecommender
from .domain import DataError
from .evaluation import build_cohort, load_validation, ranking_metrics
from .hybrid_experiment import DEFAULT_OUTPUT as HYBRID_RUN, _reference, load_hybrid_recipe
from .pipeline import digest, environment_record, load_training, source_digest, write_json

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1]/'artifacts/daemon'
SELECTION = ('within variant: meet precision floor and diversity target if possible; '
             'otherwise precision floor only; maximize mean diversity, mean precision, '
             'then threshold asc, relevance_weight desc; report unmet targets')


def evaluate_snapshots(model, snapshots, cohort, *, include_traces=False):
    rows, traces, covered, eligible_union = [], {}, set(), set()
    for user, positives in sorted(cohort.positives.items()):
        start = perf_counter()
        result = model.apply_snapshot(snapshots[user])
        elapsed = perf_counter()-start
        ids = [r['movie_id'] for r in result['recommendations']]
        eligible = set(model.counts)-set(model.seen[user])
        if (not set(ids).issubset(eligible) or result.get('fallback_reason') or
                not positives.issubset(eligible)):
            raise DataError('Main daemon cohort violated common eligibility or used fallback')
        trace = result['daemon_trace']
        covered.update(ids); eligible_union.update(eligible)
        rows.append({'user_id':user, 'relevant_count':len(positives),'movie_ids':ids,
                     'returned_count':len(ids), **ranking_metrics(ids,positives),
                     'before_diversity':trace['before_diversity'],'diversity':trace['after_diversity'],
                     'triggered':trace['applied'],'changed':trace['changed'],
                     'goal_met':trace['goal_met'],'termination_reason':trace['termination_reason'],
                     'daemon_seconds':elapsed})
        if include_traces: traces[str(user)] = result
    if not rows or any(r['diversity'] is None for r in rows):
        raise DataError('Validation cohort requires measurable pairwise diversity')
    output = {'precision_at_10':fmean(r['precision_at_10'] for r in rows),
              'recall_at_10':fmean(r['recall_at_10'] for r in rows),
              'diversity':fmean(r['diversity'] for r in rows),
              'catalogue_coverage':len(covered)/len(eligible_union),
              'unique_recommended_movies':len(covered),'coverage_denominator':len(eligible_union),
              'users':len(rows),'trigger_rate':fmean(r['triggered'] for r in rows),
              'changed_rate':fmean(r['changed'] for r in rows),
              'unmet_goals_after_intervention':sum(r['triggered'] and not r['goal_met'] for r in rows),
              'mean_cached_request_seconds':fmean(r['daemon_seconds'] for r in rows),
              'per_user':rows}
    if include_traces: output['traces'] = traces
    return output


def select_daemon_configuration(records, baselines, seeds, grid):
    groups = defaultdict(list)
    for row in records:
        groups[(row['variant'],row['threshold'],row['relevance_weight'])].append(row)
    summaries = []
    for (variant,threshold,weight), rows in groups.items():
        if sorted(r['seed'] for r in rows) != sorted(seeds):
            raise DataError('Daemon configurations must share the same unique seeds')
        summary = {'variant':variant,'threshold':threshold,'relevance_weight':weight}
        for metric in ('precision_at_10','recall_at_10','diversity','catalogue_coverage','trigger_rate','changed_rate'):
            values = [r[metric] for r in rows]
            summary[metric+'_mean'] = fmean(values)
            summary[metric+'_seed_sd'] = stdev(values) if len(values)>1 else 0.
        baseline = baselines[variant]
        p0, d0 = baseline['precision_at_10_mean'], baseline['diversity_mean']
        summary['precision_retention'] = summary['precision_at_10_mean']/p0 if p0 else None
        summary['relative_diversity_gain'] = summary['diversity_mean']/d0-1 if d0 else None
        summary['absolute_precision_difference'] = summary['precision_at_10_mean']-p0
        summary['absolute_diversity_difference'] = summary['diversity_mean']-d0
        summary['precision_floor_met'] = summary['precision_at_10_mean'] >= grid['precision_retention_target']*p0
        diversity_target = ((1+grid['relative_diversity_gain_target'])*d0 if d0 else
                            grid['zero_baseline_absolute_diversity_gain'])
        summary['diversity_target_met'] = summary['diversity_mean'] >= diversity_target
        summary['both_targets_met'] = summary['precision_floor_met'] and summary['diversity_target_met']
        summaries.append(summary)
    selected = {}
    for variant in baselines:
        variants = [r for r in summaries if r['variant']==variant]
        both = [r for r in variants if r['both_targets_met']]
        floor = [r for r in variants if r['precision_floor_met']]
        pool = both or floor
        if not pool:
            raise DataError('No daemon setting preserves the precision floor; include relevance weight 1')
        selected[variant] = min(pool,key=lambda r:(-r['diversity_mean'],-r['precision_at_10_mean'],
                                                  r['threshold'],-r['relevance_weight']))
    return selected, summaries


def load_daemon_recipe(path, movies, history, manifest):
    raw = json.loads(path.read_text(encoding='utf-8'))
    if raw.get('schema_version') != 1 or raw.get('algorithm') != 'hybrid_with_diversity_daemon':
        raise DataError('Unsupported diversity daemon recipe')
    hybrid_path = path.parent/raw['hybrid']['path']
    if digest(hybrid_path) != raw['hybrid']['sha256']:
        raise DataError('Frozen hybrid recipe checksum mismatch')
    hybrid = load_hybrid_recipe(hybrid_path,movies,history,manifest)
    return DaemonRecommender(hybrid,DaemonConfig(**raw['config']))


def daemon_input_paths(path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    hybrid_path = (path.parent/raw['hybrid']['path']).resolve()
    hybrid = json.loads(hybrid_path.read_text(encoding='utf-8'))
    return [path.resolve(),hybrid_path]+[(hybrid_path.parent/hybrid[k]['path']).resolve()
                                      for k in ('mf','encoder') if hybrid.get(k)]


def run_daemon_experiment(prepared, output, grid_path, hybrid_run=HYBRID_RUN, progress=print):
    if output.resolve().is_relative_to(prepared.resolve()) or output.resolve().is_relative_to(hybrid_run.resolve()):
        raise DataError('Daemon output must be outside prepared data and frozen hybrid experiment')
    if output.exists() and any(output.iterdir()):
        raise DataError('Daemon output is not empty; choose a new directory')
    grid = json.loads(grid_path.read_text(encoding='utf-8'))
    seeds = grid['seeds']
    if (not seeds or len(set(seeds)) != len(seeds) or grid['demo_seed'] not in seeds or
            any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or grid['variants'] != ['learned','raw']):
        raise DataError('Invalid daemon seeds or representations')
    for key in ('thresholds','relevance_weights'):
        values = grid[key]
        if (not values or values != sorted(set(values)) or
                any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in values)):
            raise DataError('Daemon grid values must be unique increasing finite values in [0, 1]')
    if 1 not in grid['relevance_weights']:
        raise DataError('Daemon grid needs relevance weight 1 for the unchanged ranking control')
    for key in ('precision_retention_target','relative_diversity_gain_target','zero_baseline_absolute_diversity_gain'):
        value = grid[key]
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
            raise DataError('Invalid empirical target')
    movies, history, manifest = load_training(prepared)
    cohort = build_cohort(history,load_validation(prepared,manifest))
    prior = json.loads((hybrid_run/'report.json').read_text(encoding='utf-8'))
    if prior['protocol']['cohort'] != cohort.counts or prior['protocol']['grid']['seeds'] != seeds:
        raise DataError('Daemon experiment must preserve hybrid cohort and seeds')
    for key,name in (('training_sha256','train.csv'),('validation_sha256','validation.csv'),('movies_sha256','movies.json')):
        if prior['protocol'][key] != manifest['file_sha256'][name]:
            raise DataError('Daemon experiment must preserve hybrid input hashes')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    references = {variant:{str(seed):{'path':str((hybrid_run/prior['recipes'][variant][str(seed)]).resolve()),
                                     'sha256':digest(hybrid_run/prior['recipes'][variant][str(seed)])}
                           for seed in seeds} for variant in grid['variants']}
    protocol = {'grid':grid,'grid_sha256':digest(grid_path),'source_code_sha256':source_digest(),
                'selection':SELECTION,'environment':environment_record(),'cohort':cohort.counts,
                'input_sha256':{k:manifest['file_sha256'][k] for k in ('train.csv','validation.csv','movies.json')},
                'hybrid_report_sha256':digest(hybrid_run/'report.json'),'hybrid_recipes':references,
                'candidate_limit':100,'recommendation_count':10,
                'similarity':'binary raw-genre cosine; absent labels become unknown',
                'diversity':'mean pairwise 1-cosine; fewer than two items is undefined',
                'mmr':'first highest relevance; then weight*hybrid+(1-weight)*(1-max_similarity_to_selected)',
                'trigger':'strictly below threshold; at most one rerank; no fallback intervention',
                'session_policy':'no simulated activity, no rolling session in offline evaluation',
                'timing_scope':'cached snapshot validation/copy/diversity/MMR; excludes hybrid scoring; not a benchmark',
                'new_training_runs':0,'final_test_evaluated':False}
    write_json(output/'protocol.json',protocol)
    records, baseline_records, models, snapshots_all = [], [], {}, {}
    start = perf_counter()
    for variant in grid['variants']:
        for seed in seeds:
            reference = references[variant][str(seed)]
            hybrid = load_hybrid_recipe(Path(reference['path']),movies,history,manifest)
            if bool(hybrid.content.encoder) != (variant=='learned') or hybrid.collaborative.config.seed != seed:
                raise DataError('Frozen hybrid representation or seed does not match experiment label')
            snapshots = {u:hybrid.recommend(u,100) for u in sorted(cohort.positives)}
            write_json(output/'snapshots'/f'{variant}_s{seed}.json',snapshots)
            snapshots_all[(variant,seed)] = snapshots
            model = DaemonRecommender(hybrid,DaemonConfig(enabled=False))
            models[(variant,seed)] = model
            baseline = evaluate_snapshots(model,snapshots,cohort)
            # Confirm the cached baseline exactly preserves stage 4 user rankings and hits.
            alpha = hybrid.alpha
            earlier = json.loads((hybrid_run/'metrics'/f'{variant}_a{alpha:g}_s{seed}.json').read_text(encoding='utf-8'))
            for now, old in zip(baseline['per_user'],earlier['per_user']):
                if any(now[k] != old[k] for k in old):
                    raise DataError('Daemon disabled path differs from frozen hybrid ranking')
            baseline_records.append({'variant':variant,'seed':seed,**{k:v for k,v in baseline.items() if k!='per_user'}})
            write_json(output/'baselines'/f'{variant}_s{seed}.json',baseline)
            for threshold in grid['thresholds']:
                for weight in grid['relevance_weights']:
                    model.daemon.config = DaemonConfig(threshold,weight)
                    measured = evaluate_snapshots(model,snapshots,cohort)
                    record = {'variant':variant,'seed':seed,'threshold':threshold,'relevance_weight':weight,**measured}
                    label = f'{variant}_t{threshold:g}_w{weight:g}_s{seed}'
                    write_json(output/'metrics'/(label+'.json'),record)
                    records.append({k:v for k,v in record.items() if k!='per_user'})
                    progress(f"{label}: P@10={measured['precision_at_10']:.4f} diversity={measured['diversity']:.4f} triggers={measured['trigger_rate']:.2%}")
    baselines = {}
    for variant in grid['variants']:
        rows = [r for r in baseline_records if r['variant']==variant]
        baselines[variant] = {metric+'_mean':fmean(r[metric] for r in rows)
                             for metric in ('precision_at_10','recall_at_10','diversity','catalogue_coverage')}
    selected, summaries = select_daemon_configuration(records,baselines,seeds,grid)
    recipes, selected_results = {}, []
    for variant, choice in selected.items():
        recipes[variant] = {}
        for seed in seeds:
            model = models[(variant,seed)]
            model.daemon.config = DaemonConfig(choice['threshold'],choice['relevance_weight'])
            measured = evaluate_snapshots(model,snapshots_all[(variant,seed)],cohort,include_traces=True)
            write_json(output/'selected_traces'/f'{variant}_s{seed}.json',measured)
            selected_results.append({'variant':variant,'seed':seed,**{k:v for k,v in measured.items() if k not in ('per_user','traces')}})
            relative = f'recipes/{variant}_s{seed}.json'
            recipe_path = output/relative
            reference = references[variant][str(seed)]
            write_json(recipe_path,{'schema_version':1,'algorithm':'hybrid_with_diversity_daemon',
                                   'config':asdict(model.daemon.config),
                                   'hybrid':{'path':_reference(Path(reference['path']),recipe_path.parent),
                                             'sha256':reference['sha256']}})
            recipes[variant][str(seed)] = relative
    report = {'protocol':protocol,'baselines':baselines,'selected':selected,
              'configuration_summaries':summaries,'trials':records,'selected_results':selected_results,
              'recipes':recipes,'demo_recipe':recipes['learned'][str(grid['demo_seed'])],
              'elapsed_seconds':perf_counter()-start,'final_test_evaluated':False}
    write_json(output/'report.json',report)
    return report
