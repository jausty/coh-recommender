"""Bounded diversity monitoring, MMR correction, and simulated session events."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from statistics import fmean

from .diversity import GenreDiversity
from .domain import DataError, Restrictions


@dataclass(frozen=True)
class DaemonConfig:
    threshold: float = .5
    relevance_weight: float = .75
    enabled: bool = True

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise DataError('Daemon enabled must be a boolean')
        for name in ('threshold','relevance_weight'):
            value = getattr(self, name)
            if type(value) not in (float,int) or not math.isfinite(value) or not 0 <= value <= 1:
                raise DataError(f'{name} must be finite in [0, 1]')


@dataclass
class SessionState:
    user_id: int
    consecutive_abandons: int = 0
    exploration_pending: bool = False
    served_diversities: list[float | None] = field(default_factory=list)

    def __post_init__(self):
        if type(self.user_id) is not int or self.user_id <= 0:
            raise DataError('Session requires a positive user ID')

    def event(self, name):
        if name == 'abandon':
            self.consecutive_abandons += 1
            if self.consecutive_abandons >= 3:
                self.exploration_pending = True
        elif name == 'complete':
            self.consecutive_abandons = 0
            self.exploration_pending = False
        elif name == 'reset':
            self.consecutive_abandons = 0
            self.exploration_pending = False
            self.served_diversities.clear()
        else:
            raise DataError('Session event must be abandon, complete or reset')

    def snapshot(self):
        return deepcopy(asdict(self))

    def rolling_diversity(self):
        # Only five complete, measurable served lists activate this monitor.
        if len(self.served_diversities) == 5 and all(v is not None for v in self.served_diversities):
            return fmean(self.served_diversities)
        return None

    def served(self, diversity):
        if diversity is not None and (not math.isfinite(diversity) or not 0 <= diversity <= 1):
            raise DataError('Served diversity must be in [0, 1] or undefined')
        self.served_diversities = (self.served_diversities+[diversity])[-5:]
        if self.exploration_pending:
            self.exploration_pending = False
            self.consecutive_abandons = 0


class FilterBubbleDaemon:
    def __init__(self, movies, config: DaemonConfig):
        self.diversity = GenreDiversity(movies)
        self.config = config

    def apply(self, candidates, k=10, *, exploration=False, rolling_diversity=None):
        if type(k) is not int or not 1 <= k <= 10:
            raise DataError('Daemon returns between one and ten items')
        if len(candidates) > 100:
            raise DataError('Daemon candidate pool cannot exceed 100 items')
        ids = [r['movie_id'] for r in candidates]
        if len(ids) != len(set(ids)) or not set(ids).issubset(self.diversity.genres):
            raise DataError('Daemon candidates must be distinct known movies')
        if any(not math.isfinite(r['score']) or not 0 <= r['score'] <= 1 for r in candidates):
            raise DataError('MMR relevance must be finite and normalized in [0, 1]')
        if ids != [r['movie_id'] for r in sorted(candidates, key=lambda r: (-r['score'],r['movie_id']))]:
            raise DataError('Daemon candidates must preserve hybrid relevance order')
        if type(exploration) is not bool or (rolling_diversity is not None and
                (not math.isfinite(rolling_diversity) or not 0 <= rolling_diversity <= 1)):
            raise DataError('Invalid daemon context')
        before = ids[:k]
        before_div = self.diversity.mean_dissimilarity(before)
        reasons = []
        if before_div is not None and before_div < self.config.threshold:
            reasons.append('low_current_diversity')
        if rolling_diversity is not None and rolling_diversity < self.config.threshold:
            reasons.append('low_rolling_five_diversity')
        if exploration:
            reasons.append('three_consecutive_abandons')
        trace = {'config': asdict(self.config), 'candidate_pool_ids': ids,
                 'before_ids': before, 'before_diversity': before_div,
                 'rolling_five_diversity': rolling_diversity, 'trigger_reasons': reasons,
                 'diversity_measure': 'mean pairwise (1 - raw-genre cosine similarity)',
                 'applied': False, 'rerank_passes': 0, 'selection_steps': []}
        selected = deepcopy(candidates[:k])
        if not self.config.enabled:
            status = 'disabled'
        elif len(before) < 2:
            status = 'insufficient_items_for_pairwise_diversity'
        elif not reasons:
            status = 'not_triggered'
        else:
            status = 'reranked'
            selected = [deepcopy(candidates[0])]
            trace['selection_steps'].append({'movie_id':ids[0], 'reason':'highest_hybrid_relevance',
                                             'mmr_score':None, 'max_similarity':None, 'novelty':None})
            remaining = {r['movie_id']:r for r in candidates[1:]}
            while len(selected) < min(k,len(candidates)):
                values = []
                for i, row in remaining.items():
                    similarity = max(self.diversity.similarity(i,s['movie_id']) for s in selected)
                    novelty = 1-similarity
                    objective = self.config.relevance_weight*row['score']+(1-self.config.relevance_weight)*novelty
                    values.append((objective, i, similarity, novelty))
                objective, i, similarity, novelty = min(values, key=lambda v: (-v[0],v[1]))
                selected.append(deepcopy(remaining.pop(i)))
                trace['selection_steps'].append({'movie_id':i, 'reason':'greedy_mmr', 'mmr_score':objective,
                                                 'max_similarity':similarity, 'novelty':novelty})
            trace['applied'] = True
            trace['rerank_passes'] = 1
        after = [r['movie_id'] for r in selected]
        after_div = self.diversity.mean_dissimilarity(after)
        goal_met = after_div >= self.config.threshold if after_div is not None else None
        if after_div is None:
            termination = 'insufficient_items'
        elif trace['applied'] and not goal_met:
            homogeneous = len({self.diversity.genres[i] for i in ids}) == 1
            termination = 'homogeneous_candidate_pool' if homogeneous else 'target_unmet_after_one_pass'
        elif trace['applied']:
            termination = 'candidate_exhaustion' if len(candidates) < k else 'requested_count_reached'
        else:
            termination = status
        trace.update({'status':status, 'after_ids':after, 'after_diversity':after_div,
                      'goal_met':goal_met, 'termination_reason':termination,
                      'changed':before != after, 'removed_ids':[i for i in before if i not in after],
                      'introduced_ids':[i for i in after if i not in before],
                      'short_list':len(selected)<k})
        if trace['applied']:
            for rank, (row, step) in enumerate(zip(selected,trace['selection_steps']),1):
                row['hybrid_rank'] = ids.index(row['movie_id'])+1
                row['rank'] = rank
                row['mmr'] = {k:step[k] for k in ('mmr_score','max_similarity','novelty')}
                row['explanation'] = row.get('explanation','Hybrid relevance')+'; selected by bounded MMR'
        return selected, trace


class DaemonRecommender:
    def __init__(self, hybrid, config: DaemonConfig):
        self.hybrid = hybrid
        self.counts, self.seen, self.movies = hybrid.counts, hybrid.seen, hybrid.movies
        self.daemon = FilterBubbleDaemon(tuple(self.movies.values()),config)

    def apply_snapshot(self, snapshot, k=10, session: SessionState | None=None):
        user = snapshot['user_id']
        if session is not None and session.user_id != user:
            raise DataError('Session belongs to a different user')
        if type(k) is not int or not 1 <= k <= 10:
            raise DataError('Daemon returns between one and ten items')
        bans = Restrictions(frozenset(snapshot['restrictions']['movie_ids']),frozenset(snapshot['restrictions']['genres']))
        eligible, _ = self.hybrid.eligible_candidates(user,k,bans)
        pool = snapshot['recommendations']
        pool_ids = [r['movie_id'] for r in pool]
        if (snapshot.get('requested_k') != 100 or len(pool_ids) != min(100,len(eligible)) or
                not set(pool_ids).issubset(eligible) or len(set(pool_ids)) != len(pool_ids) or
                pool_ids != snapshot['hybrid_trace']['candidate_pool_ids']):
            raise DataError('Daemon requires the complete valid top-100 hybrid snapshot')
        before_session = session.snapshot() if session else None
        if snapshot.get('fallback_reason'):
            rows = deepcopy(pool[:k])
            ids = [r['movie_id'] for r in rows]
            value = self.daemon.diversity.mean_dissimilarity(ids)
            trace = {'config':asdict(self.daemon.config),'status':'popularity_fallback',
                     'applied':False,'rerank_passes':0,'trigger_reasons':[], 'selection_steps':[],
                     'candidate_pool_ids':pool_ids,'before_ids':ids,'after_ids':ids,
                     'before_diversity':value,'after_diversity':value,
                     'goal_met':value >= self.daemon.config.threshold if value is not None else None,
                     'changed':False,'removed_ids':[],'introduced_ids':[],
                     'termination_reason':'personalized_hybrid_unavailable','short_list':len(rows)<k}
        else:
            rows, trace = self.daemon.apply(pool,k,
                exploration=session.exploration_pending if session else False,
                rolling_diversity=session.rolling_diversity() if session else None)
        if not {r['movie_id'] for r in rows}.issubset(set(eligible)):
            raise DataError('Identity violation after diversity reranking')
        result = deepcopy(snapshot)
        result.update({'requested_k':k,'returned_count':len(rows),'recommendations':rows,
                       'status':'ok' if len(rows)==k else 'insufficient_eligible_candidates',
                       'daemon_trace':trace})
        result['hybrid_trace']['daemon_applied'] = trace['applied']
        if trace['applied']: result['algorithm'] = 'hybrid_with_diversity_daemon'
        if session:
            session.served(trace['after_diversity'])
            result['session_trace'] = {'before':before_session,'after':session.snapshot(),
                                       'events_are_simulated':True}
        return result

    def recommend(self, user_id, k=10, restrictions=None, session=None):
        if session is not None and session.user_id != user_id:
            raise DataError('Session belongs to a different user')
        return self.apply_snapshot(self.hybrid.recommend(user_id,100,restrictions),k,session)
