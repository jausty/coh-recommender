import contextlib
from copy import deepcopy
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coh_recommender.cli import main
from coh_recommender.collaborative import MatrixFactorization, MFConfig
from coh_recommender.content import ContentRecommender, GenreAutoencoder, EncoderConfig
from coh_recommender.daemon import DaemonConfig, DaemonRecommender, FilterBubbleDaemon, SessionState
from coh_recommender.daemon_experiment import (evaluate_snapshots, load_daemon_recipe,
                                              run_daemon_experiment, select_daemon_configuration)
from coh_recommender.diversity import GenreDiversity
from coh_recommender.domain import DataError, GENRES, Movie, Restrictions
from coh_recommender.evaluation import build_cohort, load_validation
from coh_recommender.hybrid import HybridRecommender
from coh_recommender.hybrid_experiment import save_hybrid_recipe
from coh_recommender.pipeline import digest, write_json
from test_content import fixture, prepared_fixture


def small_pool():
    genres = [('Drama',),('Drama',),('Drama',),('Comedy',),('Drama','Comedy')]
    movies = tuple(Movie(i,str(i),g) for i,g in enumerate(genres,1))
    rows = [{'rank':i,'movie_id':i,'score':s,'explanation':'fixture'}
            for i,s in enumerate([1.,.95,.9,.8,.7],1)]
    return movies,rows


class DiversityTests(unittest.TestCase):
    def test_hand_calculated_cosine_and_pairwise_average(self):
        movies,_ = small_pool(); diversity=GenreDiversity(movies)
        self.assertEqual(diversity.similarity(1,2),1.)
        self.assertEqual(diversity.similarity(1,4),0.)
        self.assertAlmostEqual(diversity.similarity(1,5),1/math.sqrt(2))
        self.assertAlmostEqual(diversity.mean_dissimilarity([1,4,5]),(3-math.sqrt(2))/3)
        self.assertIsNone(diversity.mean_dissimilarity([]))
        self.assertIsNone(diversity.mean_dissimilarity([1]))
        unknown=GenreDiversity((Movie(9,'empty',()),Movie(10,'explicit',('unknown',))))
        self.assertEqual(unknown.similarity(9,10),1.)
        for ids in ([1,1],[999]):
            with self.assertRaises(DataError): diversity.mean_dissimilarity(ids)
        for bad in ((Movie(1,'bad',('bad',)),),(Movie(1,'bad',('Drama','Drama')),)):
            with self.assertRaises(DataError): GenreDiversity(bad)

    def test_independent_mmr_calculation_and_original_scores_preserved(self):
        movies,pool=small_pool(); previous=deepcopy(pool)
        rows,trace=FilterBubbleDaemon(movies,DaemonConfig(.7,.5)).apply(pool,3)
        self.assertEqual([r['movie_id'] for r in rows],[1,4,5])
        self.assertEqual(trace['before_diversity'],0.)
        self.assertAlmostEqual(trace['after_diversity'],(3-math.sqrt(2))/3)
        self.assertAlmostEqual(trace['selection_steps'][1]['mmr_score'],.5*.8+.5)
        self.assertAlmostEqual(trace['selection_steps'][2]['mmr_score'],.5*.7+.5*(1-1/math.sqrt(2)))
        self.assertEqual(trace['rerank_passes'],1)
        self.assertFalse(trace['goal_met'])
        self.assertEqual(trace['termination_reason'],'target_unmet_after_one_pass')
        self.assertEqual(trace['introduced_ids'],[4,5]); self.assertEqual(trace['removed_ids'],[2,3])
        self.assertEqual(pool,previous)
        self.assertEqual(rows[-1]['score'],.7)

    def test_disabled_boundary_and_no_trigger_paths(self):
        movies,pool=small_pool()
        rows,trace=FilterBubbleDaemon(movies,DaemonConfig(1,.5,False)).apply(pool,3,exploration=True)
        self.assertEqual(rows,pool[:3]); self.assertEqual(trace['status'],'disabled')
        _,trace=FilterBubbleDaemon(movies,DaemonConfig(0,.5)).apply(pool,3)
        self.assertEqual(trace['status'],'not_triggered')
        boundary=GenreDiversity(movies).mean_dissimilarity([1,2,4])
        subset=[pool[i-1] for i in (1,2,4)]
        _,trace=FilterBubbleDaemon(movies,DaemonConfig(boundary,.5)).apply(subset,3)
        self.assertFalse(trace['applied'])

    def test_relevance_endpoint_ties_and_possible_diversity_regression(self):
        movies,pool=small_pool()
        rows,trace=FilterBubbleDaemon(movies,DaemonConfig(1,1)).apply(pool,3)
        self.assertEqual([r['movie_id'] for r in rows],[1,2,3])
        self.assertTrue(trace['applied']); self.assertFalse(trace['changed'])
        # MMR is a greedy relevance/redundancy compromise, not monotone pairwise-diversity maximization.
        subset=[pool[i-1] for i in (1,2,4,5)]
        subset[1]['score']=.9; subset[2]['score']=.8
        rows,trace=FilterBubbleDaemon(movies,DaemonConfig(1,.5)).apply(subset,3)
        self.assertLess(trace['after_diversity'],trace['before_diversity'])
        tied=[{'movie_id':i,'score':.5} for i in (1,2,3)]
        rows,_=FilterBubbleDaemon(movies,DaemonConfig(1,0)).apply(tied,3)
        self.assertEqual([r['movie_id'] for r in rows],[1,2,3])

    def test_homogeneous_short_and_unmeasurable_lists(self):
        movies,pool=small_pool(); daemon=FilterBubbleDaemon(movies,DaemonConfig(1,.5))
        rows,trace=daemon.apply(pool[:3],10)
        self.assertEqual(len(rows),3); self.assertTrue(trace['short_list'])
        self.assertEqual(trace['termination_reason'],'homogeneous_candidate_pool')
        for candidates in ([],pool[:1]):
            _,trace=daemon.apply(candidates)
            self.assertIsNone(trace['after_diversity']); self.assertIsNone(trace['goal_met'])
            self.assertFalse(trace['applied'])

    def test_invalid_config_and_pool_contracts(self):
        movies,pool=small_pool()
        for kw in ({'threshold':-1},{'relevance_weight':float('nan')},{'enabled':1},{'threshold':True}):
            with self.assertRaises(DataError): DaemonConfig(**kw)
        daemon=FilterBubbleDaemon(movies,DaemonConfig())
        for candidates in ([pool[0],pool[0]],list(reversed(pool)),[{'movie_id':999,'score':1}],
                           [{'movie_id':1,'score':float('inf')}],pool*21):
            with self.assertRaises(DataError): daemon.apply(candidates)
        for k in (0,11,True):
            with self.assertRaises(DataError): daemon.apply(pool,k)


class SessionTests(unittest.TestCase):
    def test_third_abandon_completion_reset_and_single_served_consumption(self):
        session=SessionState(1)
        for _ in range(2): session.event('abandon')
        self.assertFalse(session.exploration_pending)
        session.event('abandon'); self.assertTrue(session.exploration_pending)
        session.served(.6)
        self.assertFalse(session.exploration_pending); self.assertEqual(session.consecutive_abandons,0)
        session.event('abandon'); session.event('complete')
        self.assertEqual(session.consecutive_abandons,0)
        for _ in range(3): session.event('abandon')
        session.event('complete'); self.assertFalse(session.exploration_pending)
        session.event('reset'); self.assertEqual(session.served_diversities,[])
        with self.assertRaises(DataError): session.event('like')

    def test_five_list_monitor_and_trigger(self):
        session=SessionState(1)
        for value in [.1,.2,.3,.4]: session.served(value)
        self.assertIsNone(session.rolling_diversity())
        session.served(.5); self.assertAlmostEqual(session.rolling_diversity(),.3)
        movies,pool=small_pool()
        _,trace=FilterBubbleDaemon(movies,DaemonConfig(.5,.75)).apply(pool,3,
                                             rolling_diversity=session.rolling_diversity())
        self.assertIn('low_rolling_five_diversity',trace['trigger_reasons'])
        session.served(.6); self.assertAlmostEqual(session.rolling_diversity(),.4)
        self.assertEqual(len(session.served_diversities),5)
        session.served(None); self.assertIsNone(session.rolling_diversity())


class DaemonIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.movies,self.history=fixture()
        self.mf=MatrixFactorization(self.movies,self.history,MFConfig()); self.mf.train_until(1)
        self.hybrid=HybridRecommender(self.mf,ContentRecommender(self.movies,self.history),.75)

    def test_identity_priority_recheck_snapshots_and_session_isolation(self):
        model=DaemonRecommender(self.hybrid,DaemonConfig(1,.5))
        session=SessionState(1)
        for _ in range(3): session.event('abandon')
        bans=Restrictions(frozenset({11}),frozenset({'unknown'}))
        snapshot=self.hybrid.recommend(1,100,bans)
        output=model.apply_snapshot(snapshot,session=session)
        self.assertNotIn(11,[r['movie_id'] for r in output['recommendations']])
        self.assertNotIn(14,[r['movie_id'] for r in output['recommendations']])
        self.assertIn('three_consecutive_abandons',output['daemon_trace']['trigger_reasons'])
        self.assertFalse(session.exploration_pending)
        self.assertTrue(output['session_trace']['before']['exploration_pending'])
        corrupt=deepcopy(snapshot); corrupt['recommendations'][0]['movie_id']=1
        with self.assertRaises(DataError): model.apply_snapshot(corrupt)
        session=SessionState(2)
        with self.assertRaises(DataError): model.recommend(1,session=session)
        self.assertEqual(session.served_diversities,[])

    def test_disabled_exact_rows_fallback_and_failed_request_does_not_consume_session(self):
        model=DaemonRecommender(self.hybrid,DaemonConfig(1,.5,False))
        actual=model.recommend(1); expected=self.hybrid.recommend(1)
        self.assertEqual(actual['recommendations'],expected['recommendations'])
        fallback=model.recommend(999,restrictions=Restrictions(frozenset({11})))
        self.assertEqual(fallback['daemon_trace']['status'],'popularity_fallback')
        self.assertNotIn(11,[r['movie_id'] for r in fallback['recommendations']])
        session=SessionState(1)
        for _ in range(3): session.event('abandon')
        with self.assertRaises(DataError): model.recommend(1,restrictions=Restrictions(frozenset({999})),session=session)
        self.assertTrue(session.exploration_pending)
        self.assertEqual(session.served_diversities,[])

    def test_selection_target_met_and_fallback_without_hiding_failure(self):
        grid={'precision_retention_target':.95,'relative_diversity_gain_target':.1,'zero_baseline_absolute_diversity_gain':.1}
        baselines={'learned':{'precision_at_10_mean':.1,'diversity_mean':.5}}
        rows=[]
        for weight,precision,div in ((.5,.08,.8),(.75,.096,.58),(1.,.1,.5)):
            for seed in [42,123]:
                rows.append({'variant':'learned','threshold':.7,'relevance_weight':weight,'seed':seed,
                             'precision_at_10':precision,'recall_at_10':.1,'diversity':div,
                             'catalogue_coverage':.2,'trigger_rate':1,'changed_rate':1})
        selected,_=select_daemon_configuration(rows,baselines,[42,123],grid)
        self.assertEqual(selected['learned']['relevance_weight'],.75)
        self.assertTrue(selected['learned']['both_targets_met'])
        for row in rows:
            if row['relevance_weight']==.75: row['diversity']=.52
        selected,_=select_daemon_configuration(rows,baselines,[42,123],grid)
        self.assertFalse(selected['learned']['both_targets_met'])
        self.assertEqual(selected['learned']['relevance_weight'],.75)
        zero={'learned':{'precision_at_10_mean':0.,'diversity_mean':0.}}
        selected,_=select_daemon_configuration(rows,zero,[42,123],grid)
        self.assertIsNone(selected['learned']['precision_retention'])
        self.assertIsNone(selected['learned']['relative_diversity_gain'])
        self.assertTrue(selected['learned']['both_targets_met'])
        with self.assertRaises(DataError): select_daemon_configuration(rows[:-1],baselines,[42,123],grid)

    def test_tiny_paired_experiment_no_test_no_retrain_and_recipe_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); prepared=root/'data'
            movies,history,manifest=prepared_fixture(prepared)
            cohort=build_cohort(history,load_validation(prepared,manifest))
            mf_path=root/'mf.json'; self.mf.save(mf_path,manifest['file_sha256']['train.csv'],manifest['file_sha256']['movies.json'])
            hybrid_run=root/'hybrid'; recipe=hybrid_run/'recipe.json'
            save_hybrid_recipe(recipe,self.hybrid,mf_path,None,manifest)
            encoder=GenreAutoencoder(movies,history,EncoderConfig()); encoder.train_until(1)
            encoder_path=root/'encoder.json'
            encoder.save(encoder_path,manifest['file_sha256']['train.csv'],manifest['file_sha256']['movies.json'])
            learned=HybridRecommender(self.mf,ContentRecommender(movies,history,encoder),.75)
            save_hybrid_recipe(hybrid_run/'learned.json',learned,mf_path,encoder_path,manifest)
            from coh_recommender.evaluation import evaluate_ranking
            write_json(hybrid_run/'metrics/raw_a0.75_s42.json',evaluate_ranking(self.hybrid,cohort))
            write_json(hybrid_run/'metrics/learned_a0.75_s42.json',evaluate_ranking(learned,cohort))
            write_json(hybrid_run/'report.json',{'protocol':{'cohort':cohort.counts,'grid':{'seeds':[42]},
                'training_sha256':manifest['file_sha256']['train.csv'],'validation_sha256':manifest['file_sha256']['validation.csv'],
                'movies_sha256':manifest['file_sha256']['movies.json']},
                'recipes':{'learned':{'42':'learned.json'},'raw':{'42':'recipe.json'}}})
            grid=root/'grid.json'
            write_json(grid,{'thresholds':[.5],'relevance_weights':[.5,1.], 'seeds':[42],'demo_seed':42,
                             'variants':['learned','raw'],'precision_retention_target':.95,
                             'relative_diversity_gain_target':.1,'zero_baseline_absolute_diversity_gain':.1})
            original_open=Path.open
            def guarded(path,*args,**kwargs):
                if path.name=='test.csv': raise AssertionError('Test labels opened')
                return original_open(path,*args,**kwargs)
            with patch.object(Path,'open',guarded),patch.object(MatrixFactorization,'train_until',side_effect=AssertionError('retrained')):
                report=run_daemon_experiment(prepared,root/'out',grid,hybrid_run,lambda _:None)
            self.assertEqual(len(report['trials']),4)
            self.assertNotIn('test.csv',report['protocol']['input_sha256'])
            self.assertFalse(report['final_test_evaluated'])
            selected=root/'out'/report['demo_recipe']
            loaded=load_daemon_recipe(selected,movies,history,manifest)
            self.assertEqual(loaded.hybrid.alpha,.75)
            for protected in (selected,hybrid_run/'learned.json',mf_path,encoder_path):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    main(['recommend','--prepared',str(prepared),'--user','1','--daemon',str(selected),'--output',str(protected)])
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(['recommend','--user','1','--daemon-off'])
            with self.assertRaises(DataError): run_daemon_experiment(prepared,root/'out',grid,hybrid_run)


if __name__=='__main__': unittest.main()
