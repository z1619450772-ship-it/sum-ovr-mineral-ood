from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from confirmation import operating_metrics,JOBS
from run_confirmation import pair_outputs,render,result_row
from common import read_json


class ReportingTests(unittest.TestCase):
    def fixture(self):
        inputs=SimpleNamespace(classes=['a','b','c'],counts=dict(a=3,b=4,c=5))
        arrays=dict(dev_threshold={},dev_id=dict(labels=np.array([0,1,2,0,1,2])),dev_ood=dict(names=np.array(['o']*4)))
        pred=dict(dev_threshold=np.zeros(6,dtype=int),dev_id=np.array([0,1,2,0,1,2]),dev_ood=np.zeros(4,dtype=int))
        scores=dict(dev_threshold=np.linspace(.3,.8,6),dev_id=np.linspace(.4,.9,6),dev_ood=np.array([.1,.2,.3,.4]))
        metrics=operating_metrics(scores,pred,arrays,inputs,.95)
        pack={r+'_'+k:v for r in scores for k,v in dict(scores=scores[r],prediction=pred[r]).items()}
        rows=dict(dev_ood=[dict(source_group=str(i)) for i in range(4)])
        return inputs,arrays,rows,pack,metrics

    def test_pair_output_creates_nested_directory(self):
        inputs,arrays,rows,pack,m=self.fixture()
        with tempfile.TemporaryDirectory(prefix='equal_report_',dir='/tmp') as tmp:
            dest=Path(tmp)/'not_created'/'nested'
            pair_outputs(inputs,arrays,rows,dict(last_uniform=pack,equal_uniform=pack),
                dict(last_uniform=m,equal_uniform=m),dest,100)
            self.assertTrue((dest/'per_id_transitions.csv').exists())
            self.assertTrue((dest/'coverage_sensitivity.csv').exists())

    def test_partial_results_never_claim_confirmation_and_floor_is_retained(self):
        *_,m=self.fixture()
        row=result_row('fold1',2027,'last_uniform',m,'test')
        gate=dict(separation={'passed':True},operating_point={'passed':True})
        with tempfile.TemporaryDirectory(prefix='equal_gate_',dir='/tmp') as tmp:
            dest=Path(tmp)
            render(dest,[row],{'fold1/headseed2027':gate},False,False)
            a=read_json(dest/'decision.json')
            self.assertFalse(a['separation_replicated']); self.assertFalse(a['all_new_pairs_finished'])
            gates={f'{f}/headseed{s}':dict(**gate) for f,s in JOBS}
            gates['fold1/headseed2027']['historical_sum_tail_floor']={'passed':False}
            render(dest,[row],gates,False,False)
            b=read_json(dest/'decision.json')
            self.assertTrue(b['separation_replicated'])
            self.assertFalse(b['all_new_operating_point_checks_passed'])
            self.assertFalse(b['final_method_confirmed'])


if __name__=='__main__': unittest.main()
