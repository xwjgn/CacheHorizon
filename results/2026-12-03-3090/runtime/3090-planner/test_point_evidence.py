"""Mutation tests on a real 3090 capture; no GPU job or measurement is created."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from point_evidence import EvidenceError, SOURCE, source_digest, validate


class PointEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=Path(__file__).resolve().parent
        cls.original=json.loads((folder/'cal-4096-512-B2.json').read_text())
        cls.config=cls.original['point']
        cls.tagged=dict(cls.original,runner_source=SOURCE,runner_source_sha256=source_digest())

    def test_old_training_and_strict_source(self):
        self.assertEqual(validate(self.original,self.config,allow_live_calibration=True)['status'],'ok')
        with self.assertRaisesRegex(EvidenceError,'attestation'):
            validate({k:v for k,v in self.original.items() if not k.startswith('runner_source')},self.config)
        result=validate(self.tagged,self.config)
        self.assertEqual(result['status'],'ok')
        self.assertEqual(result['card_budget'],'not_sampled')

    def test_previous_median_only_gate_would_accept_corrupt_evidence(self):
        for change in ('wrong_point','wrong_device','corpus','incomplete','over_budget','wrong_physical','wrong_logical','source'):
            with self.subTest(change=change):
                row=deepcopy(self.tagged)
                run=row['runs'][0]
                if change=='wrong_point': row['point']['chunk']=2048
                if change=='wrong_device': row['env']['gpu']='other'
                if change=='corpus': row['provenance']['input_ids_sha256']='0'*64
                if change=='incomplete': run['token_seconds'].pop()
                if change=='over_budget': run['peak_reserved_bytes']=self.config['budget_bytes']+1
                if change=='wrong_physical': run['counters_total']['bytes_h2d']+=1
                if change=='wrong_logical': run['stats_total']['writeback_bytes']+=1
                if change=='source': row['runner_source_sha256']='0'*64
                # The historical oracle only read outcome, repeats, E2E and output hash.
                self.assertTrue(row['outcome']=='ok' and run['e2e_seconds']>0 and len(run['tokens_sha256'])==64)
                with self.assertRaises(EvidenceError):
                    validate(row,self.config)

    def test_unattributable_execution_cannot_reject_algorithm(self):
        row=dict(self.tagged,outcome='error',error='model file unavailable',runs=[])
        self.assertEqual(validate(row,self.config)['status'],'inconclusive')
        row.update(outcome='oom',error='CUDA out of memory (origin unknown)')
        self.assertEqual(validate(row,self.config)['status'],'inconclusive')
        row['error']='CUDA out of memory. Tried to allocate 64.00 MiB. GPU 0 has a total capacity of 23.56 GiB of which 3.44 GiB is free. 20.00 GiB allowed;'
        self.assertEqual(validate(row,self.config)['status'],'oom')
        row['error']=row['error'].replace('3.44 GiB is free','2.00 MiB is free')
        self.assertEqual(validate(row,self.config)['status'],'inconclusive')

    def test_whole_card_budget_is_reported_separately(self):
        row=dict(self.tagged,observed={'card_used_sampled_peak_mib':20797,'card_samples':2})
        r=validate(row,self.config)
        self.assertEqual((r['status'],r['card_budget']),('ok','sampled_over'))
