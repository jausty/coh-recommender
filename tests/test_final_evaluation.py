import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coh_recommender.domain import DataError, Rating
from coh_recommender.final_evaluation import paired_bootstrap, open_final_once, run, selected_protocol
from coh_recommender.pipeline import digest, write_json
from test_content import prepared_fixture


def measured(users):
    return {'per_user':[{'user_id':u,'precision_at_10':v,'recall_at_10':v,'diversity':v} for u,v in users]}


class FinalEvaluationTests(unittest.TestCase):
    def test_paired_user_bootstrap_retains_seed_dependence(self):
        # Opposite seed effects cancel within every user, not just in the mean.
        off=[measured([(1,.2),(2,.4)]),measured([(1,.4),(2,.2)])]
        on=[measured([(1,.3),(2,.5)]),measured([(1,.3),(2,.1)])]
        result=paired_bootstrap(off,on,repetitions=100)
        self.assertAlmostEqual(result['precision_at_10']['difference'],0)
        for v in result['precision_at_10']['difference_ci95']: self.assertAlmostEqual(v,0)
        self.assertEqual(result['fixed_seeds'],2)
        shifted=[measured([(1,.3),(2,.5)])]
        result=paired_bootstrap(off[:1],shifted,repetitions=100)
        for v in result['diversity']['difference_ci95']: self.assertAlmostEqual(v,.1)
        self.assertEqual(result,paired_bootstrap(off[:1],shifted,repetitions=100))

    def test_missing_users_and_zero_ratios(self):
        with self.assertRaises(DataError): paired_bootstrap([measured([(1,.1)])],[measured([(2,.1)])])
        result=paired_bootstrap([measured([(1,0)])],[measured([(1,.5)])],repetitions=20)
        self.assertIsNone(result['precision_at_10']['ratio'])
        self.assertEqual(result['precision_at_10']['undefined_ratio_resamples'],20)

    def test_gate_checks_before_access_and_refuses_second_read(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp); output=base/'out'; output.mkdir()
            path=base/'test.csv'; path.write_text('user_id,movie_id,rating,timestamp\n1,2,4,20\n')
            manifest={'file_sha256':{'test.csv':digest(path)},'partitions':{'test':{'ratings':1}}}
            write_json(output/'protocol.json',{'frozen':True}); sha=digest(output/'protocol.json')
            write_json(output/'refit_complete.json',{'models':{},'protocol_sha256':sha})
            history=(Rating(1,1,4,10),)
            with self.assertRaises(DataError): open_final_once(path,manifest,history,output,'bad')
            self.assertFalse((output/'FINAL_TEST_ACCESSED.json').exists())
            self.assertEqual(len(open_final_once(path,manifest,history,output,sha)),1)
            with self.assertRaises(FileExistsError): open_final_once(path,manifest,history,output,sha)

    def test_synthetic_end_to_end_freeze_refit_then_test_and_never_overwrite(self):
        # Real model classes, tiny synthetic data; no real held-out files.
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp); prepared=base/'input'
            movies,history,manifest=prepared_fixture(prepared)
            test=prepared/'test.csv'
            later=1101
            # Include earlier validation items as final positives, but only unseen
            # items for each user; fixture has a common eligible pool.
            test.write_text('user_id,movie_id,rating,timestamp\n1,11,5,'+str(later)+'\n')
            manifest['file_sha256']['test.csv']=digest(test)
            manifest['partitions']['test']={'ratings':1}
            write_json(prepared/'manifest.json',manifest)
            protocol=selected_protocol(prepared)
            protocol['seeds']=[42]; protocol['mf']['epochs']=1; protocol['encoder']['epochs']=1
            protocol['bootstrap']['repetitions']=20
            output=base/'final'
            with patch('coh_recommender.final_evaluation.selected_protocol',return_value=protocol):
                result=run(prepared,output)
            self.assertTrue(result['final_test_evaluated'])
            self.assertEqual(result['test_file_reads'],1)
            self.assertEqual(result['hard_constraint_violations'],0)
            self.assertEqual(len(result['metrics']),8)
            with self.assertRaises(DataError): run(prepared,output)
