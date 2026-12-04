"""One final analytical evaluation after validation-only selection and refitting.

The exclusive access marker deliberately prevents a second final run in the
same output directory, including after failure. No selection happens here.
"""
import csv
import hashlib
import io
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import numpy as np
import torch

from .collaborative import MFConfig, MatrixFactorization
from .content import ContentRecommender, EncoderConfig, GenreAutoencoder
from .daemon import DaemonConfig, DaemonRecommender
from .daemon_experiment import evaluate_snapshots
from .diversity import GenreDiversity
from .domain import DataError, Rating
from .evaluation import build_cohort, evaluate_ranking, load_validation, rmse
from .hybrid import HybridRecommender
from .hybrid_experiment import save_hybrid_recipe
from .pipeline import digest, environment_record, load_training, source_digest, write_json
from .popularity import PopularityRecommender

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'artifacts/final'
STAGE5 = ROOT/'artifacts/daemon'
METRICS = ('precision_at_10', 'recall_at_10', 'diversity', 'catalogue_coverage')


def paired_bootstrap(off, on, *, repetitions=10000, seed=20261019):
    """Resample USERS, retaining all fixed trained seeds within each user."""
    if len(off) != len(on) or not off:
        raise DataError('Paired bootstrap requires matching nonempty seed records')
    users = sorted(r['user_id'] for r in off[0]['per_user'])
    if not users or len(set(users)) != len(users):
        raise DataError('Bootstrap needs unique users')
    aligned = []
    for left, right in zip(off, on):
        pair = []
        for record in (left, right):
            indexed = {r['user_id']: r for r in record['per_user']}
            if len(indexed) != len(record['per_user']) or sorted(indexed) != users:
                raise DataError('Every seed and condition must have identical users')
            pair.append(indexed)
        aligned.append(pair)
    rng = np.random.default_rng(seed)
    # One shared resampling plan also preserves covariance across metrics.
    indices = rng.integers(0, len(users), size=(repetitions, len(users)))
    output = {'users': len(users), 'fixed_seeds': len(off), 'repetitions': repetitions,
              'bootstrap_seed': seed, 'interval': '95% percentile paired user bootstrap',
              'scope': 'conditional on these fixed trained seeds; no multiplicity adjustment'}
    for metric in ('precision_at_10', 'recall_at_10', 'diversity'):
        x = np.array([fmean(pair[0][u][metric] for pair in aligned) for u in users])
        y = np.array([fmean(pair[1][u][metric] for pair in aligned) for u in users])
        xb, yb = x[indices].mean(axis=1), y[indices].mean(axis=1)
        delta = yb-xb
        valid = xb != 0
        ratios = yb[valid]/xb[valid]
        output[metric] = {'off': float(x.mean()), 'on': float(y.mean()),
                          'difference': float((y-x).mean()),
                          'difference_ci95': np.quantile(delta, [.025,.975]).tolist(),
                          'ratio': float(y.mean()/x.mean()) if x.mean() else None,
                          'ratio_ci95': np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None,
                          'undefined_ratio_resamples': int((~valid).sum())}
    output['precision_floor_met_point_estimate'] = output['precision_at_10']['ratio'] is not None and output['precision_at_10']['ratio'] >= .95
    output['diversity_target_met_point_estimate'] = output['diversity']['ratio'] is not None and output['diversity']['ratio'] >= 1.1
    return output


def open_final_once(path, manifest, history, output, expected_protocol_sha):
    """Read bytes once, only after an intact protocol and checkpoint manifest exist."""
    if digest(output/'protocol.json') != expected_protocol_sha:
        raise DataError('Frozen protocol changed before final test access')
    frozen=json.loads((output/'protocol.json').read_text(encoding='utf-8'))
    if frozen.get('source_code_sha256',source_digest()) != source_digest():
        raise DataError('Evaluation source changed after protocol freeze')
    ready = json.loads((output/'refit_complete.json').read_text(encoding='utf-8'))
    if ready['protocol_sha256'] != expected_protocol_sha:
        raise DataError('Refit does not belong to frozen protocol')
    for name, expected in ready['models'].items():
        if digest(output/name) != expected:
            raise DataError('Refitted checkpoint changed before test access')
    # Exclusive creation, never silently overwrite or retry a final access.
    with (output/'FINAL_TEST_ACCESSED.json').open('x', encoding='utf-8') as handle:
        json.dump({'utc':datetime.now(timezone.utc).isoformat(),
                   'protocol_sha256':expected_protocol_sha,'status':'access started; no retuning'},handle)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['file_sha256']['test.csv']:
        raise DataError('Final test checksum mismatch')
    rows = tuple(Rating(**{k:int(v) for k,v in r.items()})
                 for r in csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    if (len(rows) != manifest['partitions']['test']['ratings'] or not rows or
            min(r.timestamp for r in rows) <= max(r.timestamp for r in history)):
        raise DataError('Final partition count or chronology invalid')
    return rows


def selected_protocol(prepared):
    """Read previously selected settings, never infer settings from final labels."""
    mf_report = ROOT/'artifacts/stage2/report.json'
    ae_report = ROOT/'artifacts/stage3_balanced/report.json'
    mf = json.loads((mf_report.parent/json.loads(mf_report.read_text())['selected_models'][0]).read_text())
    ae = json.loads((ae_report.parent/json.loads(ae_report.read_text())['selected_models'][0]).read_text())
    variants = {}
    for variant in ('learned','raw'):
        recipe_path = STAGE5/'recipes'/f'{variant}_s42.json'
        recipe = json.loads(recipe_path.read_text())
        hybrid_path = recipe_path.parent/recipe['hybrid']['path']
        hybrid = json.loads(hybrid_path.read_text())
        variants[variant] = {'alpha':hybrid['alpha'], 'daemon':recipe['config']}
    return {'seeds':[42,123,2026], 'mf':{'config':{k:v for k,v in mf['config'].items() if k!='seed'},'epochs':mf['epochs']},
            'encoder':{'config':{k:v for k,v in ae['config'].items() if k!='seed'},'epochs':ae['epochs']},
            'variants':variants, 'k':10,'candidate_pool':100,
            'selection_evidence_sha256':{str(p):digest(p) for p in (mf_report,ae_report,STAGE5/'report.json')},
            'bootstrap':{'repetitions':10000,'seed':20261019,'unit':'paired user across all fixed seeds'},
            'main_comparison':'learned hybrid daemon off versus on; raw hybrid diagnostic',
            'targets':{'relative_diversity_gain':.10,'precision_retention':.95},
            'context':None,'simulated_events':False,'rolling_session':False,
            'cohort':'at least 10 earlier ratings, one earlier positive and one eligible test positive >=4',
            'ranking':'full earlier-observed unseen catalogue; no sampled negatives; precision denominator 10',
            'history_subgroups':[[10,49],[50,99],[100,None]],
            'timing':'CPU serial wall time on this machine; cached models, not a service benchmark',
            'refit':'train plus validation; fresh initialization and training-only genre class weights',
            'no_post_test_selection':True}


def aggregate(records):
    return {metric:{'mean':fmean(r[metric] for r in records),
                    'seed_sd':stdev(r[metric] for r in records) if len(records)>1 else 0.}
            for metric in METRICS}


def run(prepared=ROOT/'data/processed/stage1', output=OUTPUT):
    if output.exists() and any(output.iterdir()):
        raise DataError('Final output must be new and empty; do not rerun a final evaluation')
    if output.resolve().is_relative_to(prepared.resolve()):
        raise DataError('Final outputs must be outside prepared data')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    movies, train, manifest = load_training(prepared)
    validation = load_validation(prepared,manifest)
    history = train+validation
    protocol = selected_protocol(prepared)
    protocol.update({'source_code_sha256':source_digest(),'environment':environment_record(),
                     'created_utc':datetime.now(timezone.utc).isoformat(),
                     'input_sha256':manifest['file_sha256'],'history_ratings':len(history),
                     'history_users':len({r.user_id for r in history}),
                     'observed_movies':len({r.movie_id for r in history})})
    write_json(output/'protocol.json',protocol)
    protocol_sha = digest(output/'protocol.json')
    # The derived training file permits loading final checkpoints with the usual
    # hash-checked loader, without giving the interface access to test labels.
    combined = output/'prepared'
    combined.mkdir()
    with (combined/'train.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['user_id','movie_id','rating','timestamp'])
        writer.writeheader(); writer.writerows(asdict(r) for r in history)
    (combined/'movies.json').write_bytes((prepared/'movies.json').read_bytes())
    combined_manifest={'schema_version':1,'partitions':{'train':{'ratings':len(history)}},
                       'file_sha256':{name:digest(combined/name) for name in ('train.csv','movies.json')},
                       'purpose':'final refit history only; no held-out labels'}
    write_json(combined/'manifest.json',combined_manifest)
    training_sha=combined_manifest['file_sha256']['train.csv']; movie_sha=manifest['file_sha256']['movies.json']
    models={}; checkpoints={}; training_times={}
    for seed in protocol['seeds']:
        start=perf_counter()
        mf=MatrixFactorization(movies,history,MFConfig(seed=seed,**protocol['mf']['config']))
        mf.train_until(protocol['mf']['epochs'])
        ae=GenreAutoencoder(movies,history,EncoderConfig(seed=seed,**protocol['encoder']['config']))
        ae.train_until(protocol['encoder']['epochs'])
        for name,model in (('mf',mf),('encoder',ae)):
            path=output/'models'/f'{name}_s{seed}.json'
            model.save(path,training_sha,movie_sha); checkpoints[str(path.relative_to(output))]=digest(path)
        models[seed]=(mf,ae); training_times[str(seed)]=perf_counter()-start
        for variant in ('learned','raw'):
            hybrid=HybridRecommender(mf,ContentRecommender(movies,history,ae if variant=='learned' else None),
                                     protocol['variants'][variant]['alpha'])
            recipe_path=output/'recipes'/f'{variant}_s{seed}.json'
            save_hybrid_recipe(recipe_path,hybrid,output/'models'/f'mf_s{seed}.json',
                               output/'models'/f'encoder_s{seed}.json' if variant=='learned' else None,combined_manifest)
            checkpoints[str(recipe_path.relative_to(output))]=digest(recipe_path)
        print(f'Refit seed {seed} complete; final labels remain unopened',flush=True)
    write_json(output/'refit_complete.json',{'models':checkpoints,'protocol_sha256':protocol_sha,
                                           'training_seconds':training_times,'combined_training_sha256':training_sha})
    held_out=open_final_once(prepared/'test.csv',manifest,history,output,protocol_sha)
    cohort=build_cohort(history,held_out)
    cohort.counts['test_users']=cohort.counts.pop('validation_users')
    diversity=GenreDiversity(movies)
    records={}; audited=0; total_start=perf_counter()

    def measure(name,model,seed):
        nonlocal audited
        start=perf_counter(); result=evaluate_ranking(model,cohort)
        for row in result['per_user']:
            row['diversity']=diversity.mean_dissimilarity(row['movie_ids'])
        result['diversity']=fmean(r['diversity'] for r in result['per_user'])
        result['evaluation_seconds']=perf_counter()-start
        records.setdefault(name,[]).append(result); audited+=len(result['per_user'])
        write_json(output/'metrics'/f'{name}_s{seed}.json',result)

    measure('popularity',PopularityRecommender(movies,history),0)
    comparisons={}; rmse_records={}
    for seed,(mf,ae) in models.items():
        measure('mf',mf,seed)
        rmse_records[str(seed)]=rmse(mf.predict(cohort.warm_ratings),cohort.warm_ratings)
        for variant in ('learned','raw'):
            content=ContentRecommender(movies,history,ae if variant=='learned' else None)
            measure('content_'+variant,content,seed)
            hybrid=HybridRecommender(mf,content,protocol['variants'][variant]['alpha'])
            start=perf_counter()
            snapshots={u:hybrid.recommend(u,100) for u in sorted(cohort.positives)}
            scoring_seconds=perf_counter()-start
            write_json(output/'snapshots'/f'{variant}_s{seed}.json',snapshots)
            for enabled in (False,True):
                config={**protocol['variants'][variant]['daemon'],'enabled':enabled}
                model=DaemonRecommender(hybrid,DaemonConfig(**config))
                result=evaluate_snapshots(model,snapshots,cohort,include_traces=True)
                result['full_catalogue_scoring_seconds']=scoring_seconds
                name=f'hybrid_{variant}_'+('on' if enabled else 'off')
                records.setdefault(name,[]).append(result); audited+=len(result['per_user'])
                write_json(output/'metrics'/f'{name}_s{seed}.json',result)
        print(f'Final fixed-seed evaluation {seed} complete; no tuning',flush=True)
    for variant in ('learned','raw'):
        comparisons[variant]=paired_bootstrap(records[f'hybrid_{variant}_off'],records[f'hybrid_{variant}_on'],
                                             repetitions=protocol['bootstrap']['repetitions'],seed=protocol['bootstrap']['seed'])
    history_counts=Counter(r.user_id for r in history)
    subgroups={}
    for low,high in protocol['history_subgroups']:
        users={u for u in cohort.positives if history_counts[u]>=low and (high is None or history_counts[u]<=high)}
        subgroups[f'{low}-{high or "plus"}']={'users':len(users),'metrics':{name:{m:fmean(r[m] for record in runs for r in record['per_user'] if r['user_id'] in users)
                                                                                      for m in METRICS[:3]} for name,runs in records.items()} if users else {}}
    summary={'protocol_sha256':protocol_sha,'final_test_evaluated':True,'cohort':cohort.counts,
             'metrics':{name:aggregate(runs) for name,runs in records.items()},'paired_comparisons':comparisons,
             'warm_rmse':rmse_records,'subgroups':subgroups,'audited_lists':audited,'hard_constraint_violations':0,
             'evaluation_seconds':perf_counter()-total_start,'checkpoints':checkpoints,
             'limitation':'observational MovieLens offline ratings; no engagement, causal filter-bubble or long-term satisfaction claim',
             'test_file_reads':1,'no_post_test_tuning':True}
    write_json(output/'report.json',summary)
    print(json.dumps({k:summary[k] for k in ('cohort','audited_lists','warm_rmse','paired_comparisons')},indent=2),flush=True)
    return summary


if __name__=='__main__':
    run()
