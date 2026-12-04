import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from coh_recommender.cli import main
from coh_recommender.collaborative import MatrixFactorization, MFConfig
from coh_recommender.content import ContentRecommender, EncoderConfig, GenreAutoencoder
from coh_recommender.domain import DataError, GENRES, Movie, Rating, Restrictions
from coh_recommender.evaluation import build_cohort, load_validation
from coh_recommender.hybrid import HybridRecommender, normalize_scores
from coh_recommender.hybrid_experiment import (load_hybrid_recipe, run_hybrid_experiment,
                                               save_hybrid_recipe, select_hybrid_configuration)
from coh_recommender.pipeline import digest, write_json
from test_content import fixture, prepared_fixture


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.movies, self.history = fixture()
        self.mf = MatrixFactorization(self.movies, self.history, MFConfig(seed=42))
        self.mf.train_until(1)
        self.content = ContentRecommender(self.movies, self.history)

    def model(self, alpha=.5):
        return HybridRecommender(self.mf, self.content, alpha)

    def test_hand_calculated_scaling_and_constant_empty(self):
        scaled, info = normalize_scores({11: 2., 12: 4., 13: 6.})
        self.assertEqual(scaled, {11: 0., 12: .5, 13: 1.})
        self.assertEqual((info['minimum'], info['maximum']), (2., 6.))
        self.assertEqual(normalize_scores({1: -3., 2: -3.})[0], {1: .5, 2: .5})
        self.assertEqual(normalize_scores({1: 9.})[0], {1: .5})
        self.assertEqual(normalize_scores({})[0], {})
        for bad in (float('nan'), float('inf')):
            with self.assertRaises(DataError): normalize_scores({1: bad})
        with self.assertRaises(DataError): normalize_scores({1: -1e308, 2: 1e308})

    def test_independent_blend_and_banned_outliers(self):
        mf = {i: 9999. for i in self.mf.counts}
        cb = {i: -9999. for i in self.mf.counts}
        mf.update({11: 2., 12: 4., 13: 6., 14: 1000., 15: -1000.})
        cb.update({11: .8, 12: .2, 13: .5, 14: -1000., 15: 1000.})
        bans = Restrictions(frozenset({14, 15}))
        with patch.object(self.mf, 'scores', return_value=mf), patch.object(self.content, 'scores', return_value=cb):
            output = self.model(.25).recommend(1, restrictions=bans)
        # Hand calculation: .25*[0,.5,1] + .75*[1,0,.5] = [.75,.125,.625].
        self.assertEqual([r['movie_id'] for r in output['recommendations']], [11, 13, 12])
        for row, expected in zip(output['recommendations'], [.75, .625, .125]):
            self.assertAlmostEqual(row['score'], expected)
            self.assertAlmostEqual(sum(row['components'][k] for k in ('mf_contribution', 'content_contribution')), row['score'])
        self.assertEqual(output['hybrid_trace']['mf']['maximum'], 6.)
        self.assertEqual(output['hybrid_trace']['content']['minimum'], .2)
        self.assertEqual(output['eligible_candidates'], 3)

    def test_endpoints_preserve_component_ranking(self):
        bans = Restrictions(frozenset({11}), frozenset({'unknown'}))
        for alpha, component in ((0, self.content), (1, self.mf)):
            expected = component.recommend(1, restrictions=bans)
            actual = self.model(alpha).recommend(1, restrictions=bans)
            self.assertEqual([r['movie_id'] for r in actual['recommendations']],
                             [r['movie_id'] for r in expected['recommendations']])
        with patch.object(self.content, 'scores', side_effect=AssertionError('disabled content')):
            self.assertIsNone(self.model(1).recommend(1)['fallback_reason'])

    def test_bans_unknown_genres_and_exhaustion(self):
        model = self.model()
        output = model.recommend(1, restrictions=Restrictions(genres=frozenset({'Drama', 'unknown'})))
        self.assertEqual([r['movie_id'] for r in output['recommendations']], [12])
        output = model.recommend(1, restrictions=Restrictions(genres=frozenset(GENRES)))
        self.assertEqual(output['recommendations'], [])
        self.assertEqual(output['hybrid_trace']['candidate_pool_ids'], [])
        self.assertEqual(output['hybrid_trace']['mf']['count'], 0)
        self.assertEqual(output['status'], 'insufficient_eligible_candidates')
        self.assertNotIn(16, model.recommend(1)['hybrid_trace']['candidate_pool_ids'])

    def test_top100_truncation_after_normalization_and_ties(self):
        movies = tuple(Movie(i, str(i), ('Drama',)) for i in range(1, 122))
        history = tuple(Rating(1, i, 5, i) for i in range(1, 11))
        history += tuple(Rating(2, i, 5, 100+i) for i in range(11, 122))
        mf = MatrixFactorization(movies, history, MFConfig()); mf.train_until(1)
        content = ContentRecommender(movies, history)
        values = {i: float(i) for i in mf.counts}
        with patch.object(mf, 'scores', return_value=values):
            output = HybridRecommender(mf, content, .5).recommend(1, 100)
        self.assertEqual(output['hybrid_trace']['mf']['minimum'], 11.)
        self.assertEqual(output['hybrid_trace']['mf']['count'], 111)
        self.assertEqual(len(output['hybrid_trace']['candidate_pool_ids']), 100)
        self.assertEqual(output['recommendations'][-1]['movie_id'], 22)
        self.assertAlmostEqual(output['recommendations'][-1]['score'], .3)
        with patch.object(mf, 'scores', return_value={i: 1. for i in mf.counts}):
            tied = HybridRecommender(mf, content, .5).recommend(1)
        self.assertEqual([r['movie_id'] for r in tied['recommendations']], list(range(11, 21)))

    def test_fallback_and_zero_profile_at_endpoint(self):
        for user, reason in ((2, 'fewer_than_ten_training_ratings'), (999, 'user_absent_from_training')):
            output = self.model().recommend(user, restrictions=Restrictions(frozenset({11})))
            self.assertEqual(output['algorithm'], 'popularity_fallback')
            self.assertEqual(output['fallback_reason'], reason)
            self.assertNotIn(11, [r['movie_id'] for r in output['recommendations']])
        self.content.profiles[1].zero_()
        self.assertEqual(self.model(.5).recommend(1)['fallback_reason'], 'zero_norm_content_profile')
        self.assertIsNone(self.model(1).recommend(1)['fallback_reason'])

    def test_invalid_requests_weights_streams_and_mismatched_history(self):
        for alpha in (-1, 1.1, float('nan'), True, '0.5'):
            with self.assertRaises(DataError): self.model(alpha)
        for user in (0, -1, True):
            with self.assertRaises(DataError): self.model().recommend(user)
        for k in (0, 101, True):
            with self.assertRaises(DataError): self.model().recommend(1, k)
        with self.assertRaises(DataError): self.model().recommend(1, restrictions=Restrictions(frozenset({999})))
        with self.assertRaises(DataError): self.model().recommend(1, restrictions=Restrictions(genres=frozenset({'bad'})))
        for values in ({11: 1.}, {i: float('nan') for i in self.mf.counts}):
            with patch.object(self.mf, 'scores', return_value=values), self.assertRaises(DataError):
                self.model().recommend(1)
        altered = (replace(self.history[0], rating=4),) + self.history[1:]
        with self.assertRaises(DataError):
            HybridRecommender(self.mf, ContentRecommender(self.movies, altered), .5)
        self.mf.epochs = 0
        with self.assertRaises(DataError): self.model()

    def test_selection_averages_seeds_and_keeps_endpoint(self):
        records = []
        for a, scores in ((.5, [.1, .1, .4]), (.75, [.2, .2, .21]), (1., [.2, .2, .21])):
            for seed, score in zip([42, 123, 2026], scores):
                records.append({'variant': 'learned', 'alpha': a, 'seed': seed,
                                'precision_at_10': score, 'recall_at_10': .1, 'catalogue_coverage': .2})
        selected, _ = select_hybrid_configuration(records, [42, 123, 2026])
        self.assertEqual(selected['learned']['alpha'], 1.)
        with self.assertRaises(DataError): select_hybrid_configuration(records[:-1], [42, 123, 2026])

    def test_recipe_roundtrip_tampering_and_cli_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); prepared = root/'data'
            movies, history, manifest = prepared_fixture(prepared)
            mfpath = root/'mf.json'
            self.mf.save(mfpath, manifest['file_sha256']['train.csv'], manifest['file_sha256']['movies.json'])
            recipe = root/'hybrid.json'
            save_hybrid_recipe(recipe, self.model(.75), mfpath, None, manifest)
            loaded = load_hybrid_recipe(recipe, movies, history, manifest)
            self.assertEqual(loaded.recommend(1), self.model(.75).recommend(1))
            for protected in (recipe, mfpath):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(['recommend', '--prepared', str(prepared), '--user', '1', '--hybrid', str(recipe), '--output', str(protected)])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['recommend', '--user', '1', '--hybrid', str(recipe), '--model', str(mfpath)])
            original = recipe.read_text(encoding='utf-8')
            raw = json.loads(original); raw['seed'] = 123; write_json(recipe, raw)
            with self.assertRaises(DataError): load_hybrid_recipe(recipe, movies, history, manifest)
            recipe.write_text(original, encoding='utf-8'); mfpath.write_text('{}', encoding='utf-8')
            with self.assertRaises(DataError): load_hybrid_recipe(recipe, movies, history, manifest)

    def test_tiny_experiment_without_final_test_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); prepared = root/'data'
            movies, history, manifest = prepared_fixture(prepared)
            cohort = build_cohort(history, load_validation(prepared, manifest))
            encoder = GenreAutoencoder(movies, history, EncoderConfig(seed=42)); encoder.train_until(1)
            for name, model in (('mf', self.mf), ('content', encoder)):
                run = root/name; model_path = run/'model.json'
                model.save(model_path, manifest['file_sha256']['train.csv'], manifest['file_sha256']['movies.json'])
                write_json(run/'report.json', {'protocol': {
                    'training_sha256': manifest['file_sha256']['train.csv'],
                    'movies_sha256': manifest['file_sha256']['movies.json'],
                    'validation_sha256': manifest['file_sha256']['validation.csv'], 'cohort': cohort.counts},
                    'selected_models': ['model.json'], 'selected_model_sha256': {'model.json': digest(model_path)}})
            grid = root/'grid.json'
            write_json(grid, {'alphas': [0., .5, 1.], 'seeds': [42], 'demo_seed': 42,
                             'variants': ['learned', 'raw'], 'primary_variant': 'learned', 'candidate_limit': 100})
            original_open = Path.open
            def guarded(path, *args, **kwargs):
                if path.name == 'test.csv': raise AssertionError('Final test was touched')
                return original_open(path, *args, **kwargs)
            with patch.object(Path, 'open', guarded), patch.object(MatrixFactorization, 'train_until', side_effect=AssertionError('retrained MF')), patch.object(GenreAutoencoder, 'train_until', side_effect=AssertionError('retrained encoder')):
                report = run_hybrid_experiment(prepared, root/'out', grid, root/'mf', root/'content', lambda _: None)
            self.assertEqual(len(report['trials']), 6)
            self.assertFalse(report['final_test_evaluated'])
            self.assertEqual(report['protocol']['new_training_runs'], 0)
            self.assertTrue((root/'out'/report['demo_recipe']).exists())
            with self.assertRaises(DataError): run_hybrid_experiment(prepared, root/'out', grid, root/'mf', root/'content')
            with self.assertRaises(DataError): run_hybrid_experiment(prepared, prepared/'out', grid, root/'mf', root/'content')


if __name__ == '__main__': unittest.main()
