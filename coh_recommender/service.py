"""One recommendation service shared by CLI and the local interface."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json

import torch

from .context import DiscoveryIntent, condition_content
from .daemon import DaemonConfig, DaemonRecommender, SessionState
from .daemon_experiment import DEFAULT_OUTPUT, load_daemon_recipe
from .diversity import GenreDiversity
from .domain import DataError, Restrictions
from .hybrid import HybridRecommender
from .pipeline import digest, load_training
from .popularity import PopularityRecommender

PROJECT_ROOT=Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RecommendationRequest:
    user_id: int
    method: str = 'hybrid'
    variant: str = 'learned'
    k: int = 10
    bans: Restrictions = Restrictions()
    intent: DiscoveryIntent = DiscoveryIntent()
    daemon_enabled: bool = True
    override_config: DaemonConfig | None = None

    def __post_init__(self):
        if type(self.user_id) is not int or self.user_id<=0:
            raise DataError('Choose a positive profile ID')
        if self.method not in ('hybrid','collaborative','content','popularity'):
            raise DataError('Unsupported recommendation method')
        if self.variant not in ('learned','raw') or type(self.k) is not int or not 1<=self.k<=10:
            raise DataError('Unsupported representation or list size')
        if type(self.daemon_enabled) is not bool:
            raise DataError('Daemon control must be a boolean')
        if self.intent.genre in self.bans.genres:
            raise DataError('The discovery genre is also banned. Change the discovery genre or the ban.')
        if self.method not in ('hybrid','content') and self.intent.genre is not None:
            raise DataError('Discovery intent is available for hybrid and content recommendations')


class RecommendationService:
    def __init__(self, prepared=PROJECT_ROOT/'data/processed/stage1', run=DEFAULT_OUTPUT):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.prepared,self.run=Path(prepared),Path(run)
        self.movies,self.history,self.manifest=load_training(self.prepared)
        self.report=json.loads((self.run/'report.json').read_text(encoding='utf-8'))
        for key,name in (('train.csv','train.csv'),('movies.json','movies.json')):
            if self.report['protocol']['input_sha256'][key]!=self.manifest['file_sha256'][name]:
                raise DataError('Interface recipes do not match training data')
        self._models={}
        self.diversity=GenreDiversity(self.movies)
        self.popularity=PopularityRecommender(self.movies,self.history,allow_unknown_users=True)
        self.counts=Counter(r.user_id for r in self.history)
        self.positive_counts=Counter(r.user_id for r in self.history if r.rating>=4)
        self.movie_lookup={m.movie_id:m for m in self.movies}

    def model(self,variant):
        if variant not in ('learned','raw'): raise DataError('Unknown content representation')
        if variant not in self._models:
            seed=str(self.report['protocol']['grid']['demo_seed'])
            path=self.run/self.report['recipes'][variant][seed]
            self._models[variant]=load_daemon_recipe(path,self.movies,self.history,self.manifest)
        return self._models[variant]

    def compare(self,request: RecommendationRequest,session: SessionState):
        if session.user_id!=request.user_id: raise DataError('Session belongs to another profile')
        resource=self.model(request.variant)
        # Validate constraints before scoring or changing session state.
        resource.hybrid.eligible_candidates(request.user_id,request.k,request.bans)
        content,context=condition_content(resource.hybrid.content,request.user_id,request.intent)
        hybrid=(resource.hybrid if content is resource.hybrid.content else
                HybridRecommender(resource.hybrid.collaborative,content,resource.hybrid.alpha))
        config=request.override_config or resource.daemon.config
        config=replace(config,enabled=request.daemon_enabled)
        before_session=session.snapshot()
        if request.method=='hybrid':
            snapshot=hybrid.recommend(request.user_id,100,request.bans)
            before=DaemonRecommender(hybrid,replace(config,enabled=False)).apply_snapshot(snapshot,request.k)
            served=DaemonRecommender(hybrid,config).apply_snapshot(snapshot,request.k,session)
            baseline_label='Before diversity control'
        else:
            before=self.popularity.recommend(request.user_id,request.k,request.bans)
            chosen={'collaborative':resource.hybrid.collaborative,'content':content,
                    'popularity':self.popularity}[request.method]
            served=chosen.recommend(request.user_id,request.k,request.bans)
            # Popularity for a new profile is explicitly identified as a fallback.
            if request.method=='popularity' and request.user_id not in self.counts:
                served['algorithm']='popularity_fallback'
                served['fallback_reason']='user_absent_from_training'
            session.served(self.diversity.mean_dissimilarity([r['movie_id'] for r in served['recommendations']]))
            served['session_trace']={'before':before_session,'after':session.snapshot(),'events_are_simulated':True}
            baseline_label='Popularity reference'
        ids_before=[r['movie_id'] for r in before['recommendations']]
        ids_after=[r['movie_id'] for r in served['recommendations']]
        return {'request':asdict(request),'baseline_label':baseline_label,'baseline':before,'served':served,
                'context_trace':context,'diversity_before':self.diversity.mean_dissimilarity(ids_before),
                'diversity_after':self.diversity.mean_dissimilarity(ids_after),
                'provenance':{'training_sha256':self.manifest['file_sha256']['train.csv'],
                              'movies_sha256':self.manifest['file_sha256']['movies.json'],
                              'seed':resource.hybrid.collaborative.config.seed,
                              'held_out_labels_loaded':False},
                'settings_policy':'demo overrides are not retuned or used as final evaluation settings'}


class DemoController:
    """Owned by one browser session; model data and profile sessions never live in global UI caches."""
    def __init__(self,service):
        self.service=service
        self.sessions={}
        self.last_results={}
        self.generation_count=0

    def session(self,user_id):
        if user_id not in self.sessions: self.sessions[user_id]=SessionState(user_id)
        return self.sessions[user_id]

    def event(self,user_id,name):
        self.session(user_id).event(name)
        if name=='reset': self.last_results.pop(user_id,None)

    def generate(self,request):
        result=self.service.compare(request,self.session(request.user_id))
        self.generation_count+=1
        result['generation_number']=self.generation_count
        self.last_results[request.user_id]=result
        return result

    def export(self,user_id):
        if user_id not in self.last_results: raise DataError('Generate a list before exporting')
        def json_default(value):
            if isinstance(value,(frozenset,set)): return sorted(value)
            raise TypeError(type(value).__name__)
        return json.dumps(self.last_results[user_id],default=json_default,ensure_ascii=False,indent=2,sort_keys=True)
