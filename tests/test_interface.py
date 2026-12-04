import contextlib
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from streamlit.testing.v1 import AppTest

from coh_recommender.cli import main
from coh_recommender.collaborative import MatrixFactorization,MFConfig
from coh_recommender.content import ContentRecommender,GenreAutoencoder,EncoderConfig
from coh_recommender.context import DiscoveryIntent,condition_content
from coh_recommender.daemon import DaemonConfig,SessionState
from coh_recommender.domain import DataError,Restrictions
from coh_recommender.hybrid import HybridRecommender
from coh_recommender.hybrid_experiment import save_hybrid_recipe
from coh_recommender.pipeline import digest,write_json
from coh_recommender.service import DemoController,RecommendationRequest,RecommendationService
from test_content import fixture,prepared_fixture

ROOT=Path(__file__).resolve().parents[1]


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.movies,self.history=fixture()
        self.content=ContentRecommender(self.movies,self.history)

    def test_unit_profile_blend_matches_hand_calculation_without_mutation(self):
        original=self.content.profiles[1].clone()
        view,trace=condition_content(self.content,1,DiscoveryIntent('Drama',.25))
        # Historical positive unit vector: [5,4]/sqrt(41); train Drama centroid: [1,.25].
        index={g:i for i,g in enumerate(__import__('coh_recommender.domain',fromlist=['GENRES']).GENRES)}
        expected_drama=.75*5/math.sqrt(41)+.25*1/math.sqrt(1.0625)
        expected_comedy=.75*4/math.sqrt(41)+.25*.25/math.sqrt(1.0625)
        self.assertAlmostEqual(view.profiles[1][index['Drama']].item(),expected_drama,places=6)
        self.assertAlmostEqual(view.profiles[1][index['Comedy']].item(),expected_comedy,places=6)
        self.assertTrue(torch.equal(original,self.content.profiles[1]))
        self.assertIsNot(view.profiles,self.content.profiles)
        self.assertEqual(trace['prototype_training_items'],4)
        self.assertTrue(trace['applied'])
        self.assertGreater(view.scores(1)[11],self.content.scores(1)[11])
        result=view.recommend(1)
        self.assertIn('explicit bounded intent',result['profile_weighting'])
        self.assertTrue(result['discovery_trace']['applied'])

    def test_zero_and_absent_intent_exactly_preserve_historical_model(self):
        for intent in (DiscoveryIntent(),DiscoveryIntent('Comedy',0)):
            view,trace=condition_content(self.content,1,intent)
            self.assertIs(view,self.content); self.assertFalse(trace['applied'])
            self.assertEqual(view.recommend(1),self.content.recommend(1))
        for bad in (DiscoveryIntent('War'),DiscoveryIntent('Comedy')):
            user=1 if bad.genre=='War' else 99999
            view,trace=condition_content(self.content,user,bad)
            self.assertIs(view,self.content); self.assertFalse(trace['applied'])
        for args in (('unknown',.25),('bad',.25),('Drama',.51),('Drama',float('nan')),('Drama',True)):
            with self.assertRaises(DataError): DiscoveryIntent(*args)

    def test_learned_view_and_unavailable_centroid(self):
        encoder=GenreAutoencoder(self.movies,self.history,EncoderConfig()); encoder.train_until(2)
        content=ContentRecommender(self.movies,self.history,encoder)
        saved=content.profiles[1].clone()
        view,trace=condition_content(content,1,DiscoveryIntent('Comedy',.5))
        self.assertTrue(trace['applied']); self.assertEqual(len(view.profiles[1]),encoder.config.dimensions)
        self.assertTrue(torch.equal(saved,content.profiles[1]))
        # Learned vectors are inference tensors: construct a separate degenerate fixture.
        content.vectors=torch.zeros(content.vectors.shape)
        view,trace=condition_content(content,1,DiscoveryIntent('Comedy'))
        self.assertEqual(trace['reason'],'zero_norm_genre_centroid')


def make_service_fixture(root):
    prepared=root/'data'; movies,history,manifest=prepared_fixture(prepared)
    mf=MatrixFactorization(movies,history,MFConfig()); mf.train_until(1)
    mf_path=root/'mf.json'; mf.save(mf_path,manifest['file_sha256']['train.csv'],manifest['file_sha256']['movies.json'])
    enc=GenreAutoencoder(movies,history,EncoderConfig()); enc.train_until(2)
    ep=root/'encoder.json'; enc.save(ep,manifest['file_sha256']['train.csv'],manifest['file_sha256']['movies.json'])
    run=root/'daemon'; recipes={}
    for variant in ('learned','raw'):
        hybrid=HybridRecommender(mf,ContentRecommender(movies,history,enc if variant=='learned' else None),.75)
        hp=root/(variant+'_hybrid.json')
        save_hybrid_recipe(hp,hybrid,mf_path,ep if variant=='learned' else None,manifest)
        relative=variant+'.json'; recipes[variant]={'42':relative}
        write_json(run/relative,{'schema_version':1,'algorithm':'hybrid_with_diversity_daemon',
                                 'config':{'threshold':.5,'relevance_weight':.5,'enabled':True},
                                 'hybrid':{'path':str(hp),'sha256':digest(hp)}})
    write_json(run/'report.json',{'protocol':{'grid':{'demo_seed':42},'input_sha256':manifest['file_sha256']},
                                 'recipes':recipes})
    return prepared,run


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.root=Path(self.temporary.name)
        self.prepared,self.run=make_service_fixture(self.root)
        self.controller=DemoController(RecommendationService(self.prepared,self.run))

    def tearDown(self): self.temporary.cleanup()

    def test_session_serves_once_and_export_does_not_serve(self):
        c=self.controller
        for _ in range(3): c.event(1,'abandon')
        result=c.generate(RecommendationRequest(1))
        self.assertIn('three_consecutive_abandons',result['served']['daemon_trace']['trigger_reasons'])
        self.assertEqual(len(c.session(1).served_diversities),1)
        self.assertFalse(c.session(1).exploration_pending)
        for _ in range(2): json.loads(c.export(1))
        self.assertEqual(c.generation_count,1)
        self.assertEqual(len(c.session(1).served_diversities),1)
        self.assertEqual(c.session(2).served_diversities,[])
        c.event(1,'reset'); self.assertNotIn(1,c.last_results)

    def test_invalid_bans_and_conflicting_intent_do_not_consume_session(self):
        c=self.controller
        for _ in range(3): c.event(1,'abandon')
        before=c.session(1).snapshot()
        with self.assertRaises(DataError):
            c.generate(RecommendationRequest(1,bans=Restrictions(frozenset({999}))))
        self.assertEqual(c.session(1).snapshot(),before); self.assertEqual(c.generation_count,0)
        with self.assertRaises(DataError):
            RecommendationRequest(1,bans=Restrictions(genres=frozenset({'Drama'})),intent=DiscoveryIntent('Drama'))
        self.assertEqual(c.session(1).snapshot(),before)

    def test_methods_context_hard_bans_and_fallback(self):
        c=self.controller
        for variant in ('learned','raw'):
            for method in ('hybrid','collaborative','content','popularity'):
                intent=DiscoveryIntent('Comedy') if method in ('hybrid','content') else DiscoveryIntent()
                result=c.generate(RecommendationRequest(1,method,variant,bans=Restrictions(frozenset({11}),frozenset({'unknown'})),intent=intent))
                ids=[r['movie_id'] for r in result['served']['recommendations']]
                self.assertTrue(set(ids).issubset({12,13,15}))
                self.assertFalse(result['provenance']['held_out_labels_loaded'])
        result=c.generate(RecommendationRequest(99999,intent=DiscoveryIntent('Comedy')))
        self.assertEqual(result['served']['algorithm'],'popularity_fallback')
        self.assertFalse(result['context_trace']['applied'])

    def test_cli_and_ui_service_match_without_validation_or_test_access(self):
        original_open=Path.open
        def guarded(path,*args,**kwargs):
            if path.name in ('validation.csv','test.csv'): raise AssertionError('Held-out labels touched by interface')
            return original_open(path,*args,**kwargs)
        request=RecommendationRequest(1,variant='raw',bans=Restrictions(frozenset({11})),intent=DiscoveryIntent('Comedy',.25))
        with patch.object(Path,'open',guarded):
            expected=json.loads(self.controller.generate(request) and self.controller.export(1))
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(['demo-compare','--user','1','--variant','raw','--ban-movie','11',
                                       '--intent-genre','Comedy','--prepared',str(self.prepared),'--run',str(self.run)]),0)
        actual=json.loads(stdout.getvalue())
        self.assertEqual(actual,expected)
        protected=self.root/'mf.json'
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            main(['demo-compare','--user','1','--prepared',str(self.prepared),'--run',str(self.run),'--output',str(protected)])


class InterfaceTests(unittest.TestCase):
    def app(self): return AppTest.from_file(str(ROOT/'streamlit_app.py'),default_timeout=30).run()
    def generate(self,app):
        return app.button(key='FormSubmitter:recommendation_setup-Generate recommendations').click().run()

    def test_real_interface_generation_events_reruns_and_download(self):
        app=self.app(); self.assertFalse(app.exception)
        self.assertEqual(app.session_state['controller'].generation_count,0)
        self.generate(app); self.assertFalse(app.exception); self.assertEqual(len(app.dataframe),2)
        c=app.session_state['controller']; self.assertEqual(c.generation_count,1)
        for _ in range(3): app.button(key='abandon').click().run()
        self.assertTrue(c.session(1).exploration_pending)
        self.assertEqual(c.generation_count,1)
        app.run(); self.assertEqual(c.generation_count,1)
        self.generate(app); self.assertFalse(app.exception)
        self.assertFalse(c.session(1).exploration_pending)
        self.assertEqual(len(c.session(1).served_diversities),2)
        self.assertIn('three_consecutive_abandons',c.last_results[1]['served']['daemon_trace']['trigger_reasons'])
        self.assertFalse(any('Exploration is ready' in i.value for i in app.info))
        app.selectbox(key='profile').select(99999).run()
        self.assertEqual(c.session(99999).served_diversities,[])
        self.generate(app); self.assertTrue(app.warning)
        app.button(key='reset').click().run(); self.assertNotIn(99999,c.last_results)

    def test_real_interface_intent_bans_override_and_failure_preserves_result(self):
        app=self.app()
        app.selectbox(key='discovery').select('Comedy')
        app.multiselect(key='banned_genres').set_value(['Thriller'])
        self.generate(app); self.assertFalse(app.exception)
        c=app.session_state['controller']; previous=c.last_results[1]
        self.assertTrue(previous['context_trace']['applied'])
        for row in previous['served']['recommendations']: self.assertNotIn('Thriller',row['genres'])
        app.multiselect(key='banned_genres').set_value(['Comedy'])
        self.generate(app); self.assertTrue(app.error)
        self.assertEqual(c.generation_count,1)
        self.assertIs(c.last_results[1],previous)
        app.checkbox(key='use_validated').uncheck().run()
        app.slider(key='threshold_learned').set_value(.7)
        app.slider(key='weight_learned').set_value(.9)
        app.multiselect(key='banned_genres').set_value([])
        self.generate(app); self.assertFalse(app.exception)
        self.assertEqual(c.last_results[1]['served']['daemon_trace']['config']['threshold'],.7)


if __name__=='__main__': unittest.main()
