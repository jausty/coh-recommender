"""Rebuild selected demonstration models locally from official MovieLens data."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from coh_recommender.collaborative import MatrixFactorization,MFConfig
from coh_recommender.content import GenreAutoencoder,EncoderConfig,ContentRecommender
from coh_recommender.hybrid import HybridRecommender
from coh_recommender.hybrid_experiment import save_hybrid_recipe
from coh_recommender.pipeline import prepare,load_training,digest,write_json,source_digest

URL='https://files.grouplens.org/datasets/movielens/ml-100k.zip'
SHA='50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='Reuse an official MovieLens ZIP already downloaded')
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/demo_config.json').read_text(encoding='utf-8'))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    archive=ROOT/'data/raw/ml-100k.zip';archive.parent.mkdir(parents=True,exist_ok=True)
    if args.archive:
        if digest(args.archive)!=SHA:raise ValueError('Supplied archive checksum mismatch')
        if not archive.exists() and args.archive.resolve()!=archive.resolve():shutil.copy2(args.archive,archive)
    if not archive.exists():
        partial=archive.with_suffix('.download')
        if partial.exists():raise FileExistsError('Inspect the previous partial download before retrying')
        print('Downloading official MovieLens data over HTTPS...',flush=True)
        urllib.request.urlretrieve(URL,partial)
        if digest(partial)!=SHA:raise ValueError('Downloaded archive checksum mismatch')
        partial.replace(archive)
    if digest(archive)!=SHA:raise ValueError('Existing archive checksum mismatch')
    prepared=ROOT/'data/processed/stage1'
    if not prepared.exists():prepare(archive,prepared)
    movies,history,manifest=load_training(prepared)
    for name,expected in config['prepared_sha256'].items():
        if manifest['file_sha256'][name]!=expected:raise ValueError('Prepared input mismatch: '+name)
    training=manifest['file_sha256']['train.csv'];metadata=manifest['file_sha256']['movies.json']
    paths={'mf':ROOT/'artifacts/stage2/models/selected_s42.json',
           'encoder':ROOT/'artifacts/stage3_balanced/models/selected_s42.json'}
    models={}
    for key,klass,cfg in [('mf',MatrixFactorization,MFConfig),('encoder',GenreAutoencoder,EncoderConfig)]:
        path=paths[key]
        if path.exists():
            if digest(path)!=config['expected_checkpoint_sha256'][key]:raise ValueError('Existing checkpoint differs: '+key)
            model=klass.load(path,movies,history,training,metadata)
        else:
            model=klass(movies,history,cfg(**config[key]['config']))
            model.train_until(config[key]['epochs']);model.save(path,training,metadata)
            if digest(path)!=config['expected_checkpoint_sha256'][key]:
                raise ValueError('Checkpoint differs from the reference runtime. Inspect runtime versions before proceeding: '+key)
        models[key]=model
        write_json(path.parents[1]/'report.json',{'purpose':'Selected-configuration rebuild, not a new validation search',
            'selected_models':['models/'+path.name],
            'selected_model_sha256':{'models/'+path.name:digest(path)}})
        print(f'Selected {key} checkpoint verified.',flush=True)
    run=ROOT/'artifacts/daemon';recipes={}
    for variant in ('learned','raw'):
        hybrid=HybridRecommender(models['mf'],ContentRecommender(movies,history,models['encoder'] if variant=='learned' else None),config['alpha'])
        hp=run/'hybrid'/f'{variant}_s42.json'
        if hp.exists():
            saved=json.loads(hp.read_text(encoding='utf-8'))
            if saved['mf']['sha256']!=digest(paths['mf']):raise ValueError('Existing recipe differs')
        else:save_hybrid_recipe(hp,hybrid,paths['mf'],paths['encoder'] if variant=='learned' else None,manifest)
        recipe=run/'recipes'/f'{variant}_s42.json'
        write_json(recipe,{'schema_version':1,'algorithm':'hybrid_with_diversity_daemon',
            'config':config['daemon'][variant],
            'hybrid':{'path':'../hybrid/'+hp.name,'sha256':digest(hp)}})
        recipes[variant]={'42':'recipes/'+recipe.name}
    write_json(run/'report.json',{'purpose':'Local selected-model service descriptor',
        'protocol':{'grid':{'demo_seed':42},'input_sha256':manifest['file_sha256']},'recipes':recipes})
    write_json(ROOT/'artifacts/demo_rebuild.json',{
        'checkpoint_sha256':{key:digest(path) for key,path in paths.items()},
        'source_code_sha256':source_digest(),'history_ratings':len(history),
        'final_labels_used_for_training':False,'new_final_analytical_evaluations':0})
    print('Demo ready. Start the interface with: python -m streamlit run streamlit_app.py')


if __name__=='__main__':main()
