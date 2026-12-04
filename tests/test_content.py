import contextlib
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from coh_recommender.cli import main
from coh_recommender.content import (ContentRecommender, EncoderConfig, GenreAutoencoder,
                                     cosine_scores, genre_matrix, weighted_profile)
from coh_recommender.content_experiment import (SELECTION, run_content_experiment,
                                                select_content_configuration)
from coh_recommender.domain import DataError, GENRES, Movie, Rating, Restrictions
from coh_recommender.pipeline import digest, write_json

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def fixture():
    genres = [('Drama',), ('Comedy',)] + [('Horror',)]*8 + [
        ('Drama',), ('Comedy',), ('Drama', 'Comedy'), (), ('Drama',), ('War',)]
    movies = tuple(Movie(i, f'Movie {i}', g) for i, g in enumerate(genres, 1))
    history = tuple(Rating(1, i, 5 if i == 1 else 4 if i == 2 else 1, i)
                    for i in range(1, 11))
    history += tuple(Rating(2, i, 5, 100+i) for i in range(11, 16))
    return movies, history


def prepared_fixture(path):
    movies, history = fixture()
    path.mkdir()
    held = (Rating(1, 13, 5, 1000), Rating(1, 12, 3, 1001))
    write_json(path / 'movies.json', [asdict(m) for m in movies])
    for name, rows in [('train', history), ('validation', held)]:
        (path / f'{name}.csv').write_text('user_id,movie_id,rating,timestamp\n' +
            ''.join(f'{r.user_id},{r.movie_id},{r.rating},{r.timestamp}\n' for r in rows), encoding='utf-8')
    manifest = {'schema_version': 1, 'data_quality': {'archive_sha256': 'synthetic'},
                'partitions': {'train': {'ratings': len(history), 'last_timestamp': 115},
                               'validation': {'ratings': len(held)}},
                'file_sha256': {n: digest(path/n) for n in ('train.csv', 'validation.csv', 'movies.json')}}
    write_json(path/'manifest.json', manifest)
    return movies, history, manifest


class ContentTests(unittest.TestCase):
    def test_multilabel_genres_missing_and_invalid(self):
        matrix = genre_matrix((Movie(1, 'Multi', ('Drama','Comedy')), Movie(2, 'Missing', ())))
        self.assertEqual(matrix.shape, (2, 19))
        self.assertEqual(matrix[0].sum().item(), 2)
        self.assertEqual(matrix[1, GENRES.index('unknown')].item(), 1)
        for genres in [('Drama','Drama'), ('Typo',)]:
            with self.assertRaises(DataError):
                genre_matrix((Movie(1, 'Bad', genres),))

    def test_hand_calculated_weighted_profile_and_cosine(self):
        profile = weighted_profile(torch.eye(2), torch.tensor([5., 4.]))
        torch.testing.assert_close(profile, torch.tensor([5/9, 4/9]))
        scores = cosine_scores(profile, torch.tensor([[1.,0.], [0.,1.], [1.,1.], [0.,0.]]))
        for actual, expected in zip(scores.tolist(), [5/math.sqrt(41), 4/math.sqrt(41), 9/math.sqrt(82), 0]):
            self.assertAlmostEqual(actual, expected, places=6)
        with self.assertRaises(DataError):
            weighted_profile(torch.eye(2), torch.tensor([0.,0.]))

    def test_raw_scores_use_only_positive_ratings_and_shared_bans(self):
        movies, history = fixture()
        model = ContentRecommender(movies, history)
        result = model.recommend(1)
        self.assertEqual([r['movie_id'] for r in result['recommendations']], [13,11,15,12,14])
        self.assertEqual(result['positive_history_count'], 2)
        self.assertEqual(result['status'], 'insufficient_eligible_candidates')
        self.assertEqual(model.profiles[1][GENRES.index('Horror')].item(), 0)
        blocked = model.recommend(1, restrictions=Restrictions(genres=frozenset({'Drama','unknown'})))
        self.assertEqual([r['movie_id'] for r in blocked['recommendations']], [12])
        self.assertNotIn(16, model.scores(1))
        self.assertEqual(model.recommend(1, restrictions=Restrictions(genres=frozenset(GENRES)))['returned_count'],0)

    def test_fallbacks_invalid_users_and_repeated_calls(self):
        movies, history = fixture()
        history += tuple(Rating(3, i, 2, 200+i) for i in range(1,11))
        model = ContentRecommender(movies, history)
        before = model.recommend(1)
        for user, reason in [(2,'fewer_than_ten_training_ratings'),(3,'no_positive_training_rating'),
                             (999,'user_absent_from_training')]:
            self.assertEqual(model.recommend(user)['fallback_reason'],reason)
        for user in [0, True, -1]:
            with self.assertRaises(DataError): model.recommend(user)
        model.recommend(1,restrictions=Restrictions(frozenset({13})))
        self.assertEqual(before, model.recommend(1))

    def test_encoder_bce_zero_logits_and_learning(self):
        movies, history = fixture()
        model = GenreAutoencoder(movies,history,EncoderConfig())
        with torch.no_grad():
            for parameter in model.network.parameters(): parameter.zero_()
        self.assertAlmostEqual(model.reconstruction()['bce'],math.log(2),places=6)
        learned = GenreAutoencoder(movies,history,EncoderConfig())
        before = learned.reconstruction()['bce']
        learned.train_until(150)
        self.assertLess(learned.reconstruction()['bce'], before/2)

    def test_future_movies_and_interaction_frequency_do_not_train_encoder(self):
        movies, history = fixture()
        one = GenreAutoencoder(movies,history,EncoderConfig())
        changed = movies[:-1]+(Movie(16,'Different future metadata',('Thriller',)),)
        repeated_history = history+tuple(Rating(9,r.movie_id,1,300+i) for i,r in enumerate(history))
        two = GenreAutoencoder(changed,repeated_history,EncoderConfig())
        one.train_until(10); two.train_until(10)
        self.assertNotIn(16,one.item_ids)
        for key, value in one.network.state_dict().items():
            self.assertTrue(torch.equal(value,two.network.state_dict()[key]),key)

    def test_adam_state_survives_in_memory_continuation(self):
        movies,history = fixture()
        one = GenreAutoencoder(movies,history,EncoderConfig())
        two = GenreAutoencoder(movies,tuple(reversed(history)),EncoderConfig())
        one.train_until(10); two.train_until(5); two.train_until(10)
        for key,value in one.network.state_dict().items():
            self.assertTrue(torch.equal(value,two.network.state_dict()[key]),key)

    def test_balanced_weights_are_train_only_capped_and_recover_positives(self):
        movies,history=fixture()
        encoder=GenreAutoencoder(movies,history,EncoderConfig(loss_mode='balanced',positive_weight_cap=3))
        # 15 observed movies: Drama in 4, Comedy in 3, unknown in 1, War in 0.
        self.assertAlmostEqual(encoder.positive_weights[GENRES.index('Drama')].item(),11/4)
        self.assertEqual(encoder.positive_weights[GENRES.index('Comedy')].item(),3)
        self.assertEqual(encoder.positive_weights[GENRES.index('unknown')].item(),3)
        self.assertEqual(encoder.positive_weights[GENRES.index('War')].item(),1)
        encoder.train_until(150)
        self.assertGreater(encoder.reconstruction()['positive_recall'],0.8)

    def test_zero_latent_profile_uses_valid_popularity_fallback(self):
        movies,history = fixture()
        encoder = GenreAutoencoder(movies,history,EncoderConfig())
        encoder.train_until(1)
        with torch.no_grad():
            for parameter in encoder.network.parameters(): parameter.zero_()
        model = ContentRecommender(movies,history,encoder)
        result = model.recommend(1,restrictions=Restrictions(frozenset({11})))
        self.assertEqual(result['fallback_reason'],'zero_norm_content_profile')
        self.assertEqual(result['algorithm'],'popularity_fallback')
        self.assertNotIn(11,[r['movie_id'] for r in result['recommendations']])

    def test_serialization_and_corruption_guards(self):
        movies,history = fixture()
        encoder = GenreAutoencoder(movies,history,EncoderConfig())
        encoder.train_until(5)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'encoder.json'
            encoder.save(path,'train','movies')
            loaded=GenreAutoencoder.load(path,movies,history,'train','movies')
            self.assertTrue(torch.equal(encoder.encode(movies),loaded.encode(movies)))
            with self.assertRaisesRegex(DataError,'cannot resume'): loaded.train_until(10)
            with self.assertRaisesRegex(DataError,'match'):
                GenreAutoencoder.load(path,movies,history,'wrong','movies')
            raw=json.loads(path.read_text()); raw['genres'].reverse(); path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(DataError,'ordering'):
                GenreAutoencoder.load(path,movies,history,'train','movies')

    def test_invalid_config_and_untrained_encoder(self):
        for kwargs in [{'dimensions':19},{'hidden':1},{'learning_rate':float('nan')},{'seed':True}]:
            with self.assertRaises(DataError): EncoderConfig(**kwargs)
        movies,history=fixture()
        with self.assertRaisesRegex(DataError,'Train or load'):
            ContentRecommender(movies,history,GenreAutoencoder(movies,history,EncoderConfig()))


class ContentExperimentTests(unittest.TestCase):
    def test_selection_uses_seed_means_and_not_reconstruction_loss(self):
        rows=[]
        for dimension,precisions,bce in [(4,[.8,.1,.1],.01),(8,[.4,.4,.4],.5)]:
            for seed,precision in zip([42,123,2026],precisions):
                rows.append({'config':{'dimensions':dimension,'learning_rate':.01,'seed':seed},
                             'epochs':10,'precision_at_10':precision,'recall_at_10':.1,
                             'catalogue_coverage':.5,'reconstruction_bce':bce})
        selected,_=select_content_configuration(rows,[42,123,2026])
        self.assertEqual(selected['dimensions'],8)
        with self.assertRaisesRegex(DataError,'seed set'):
            select_content_configuration(rows[:-1],[42,123,2026])

    def test_grid_and_cli_never_open_test_and_protect_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); prepared=root/'prepared'
            movies,history,manifest=prepared_fixture(prepared)
            grid={'schema_version':1,'selection':SELECTION,'dimensions':[2],'hidden':4,
                  'learning_rates':[.01],'weight_decay':.0001,'checkpoints':[1,2],
                  'seeds':[42,123,2026],'demo_seed':42}
            write_json(root/'grid.json',grid)
            original=Path.open
            def guarded(path,*args,**kwargs):
                if path.name=='test.csv': self.fail('Content runner opened final test labels')
                return original(path,*args,**kwargs)
            with patch.object(Path,'open',guarded):
                report=run_content_experiment(prepared,root/'run',root/'grid.json',progress=lambda _:None)
            self.assertEqual(len(report['trials']),6)
            self.assertEqual(report['raw_genres']['users'],1)
            self.assertEqual(report['protocol']['training_catalogue_size'],15)
            encoder=root/'run'/report['demo_model']
            before=digest(encoder)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['recommend','--prepared',str(prepared),'--user','1',
                                       '--content','learned','--encoder',str(encoder)]),0)
            for extra in [['--content','learned'],['--encoder',str(encoder)],
                          ['--content','raw','--model','unused.json'],
                          ['--content','learned','--encoder',str(encoder),'--output',str(encoder)]]:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main(['recommend','--prepared',str(prepared),'--user','1']+extra)
                self.assertEqual(error.exception.code,2)
            self.assertEqual(digest(encoder),before)
            with self.assertRaisesRegex(DataError,'not empty'):
                run_content_experiment(prepared,root/'run',root/'grid.json')


if __name__=='__main__': unittest.main()
