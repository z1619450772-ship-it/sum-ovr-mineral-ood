"""Synthetic formula, guard, determinism and resume tests; no real test data."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F

from baseline_spec import ARMS, BY_NAME, configuration, validate_matrix, assert_identity, inside
from baseline_methods import (BaselineHead, class_prior, energy_margin_fit, energy_penalty,
    prior_adjustment, calibrated_delta, imood_parts, loss_parts, head_scores,
    fit_principal_space, neco_scores, fdbd_scores)


class FormulaTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(107)
        self.initial={'linear.weight':torch.randn(3,8)*.1,'linear.bias':torch.zeros(3)}
        self.xi=torch.randn(6,8);self.xa=torch.randn(7,8)
        self.y=torch.tensor([0,1,2,0,1,0]);self.prior=torch.tensor([.5,.3,.2])
        self.weights=torch.tensor([.7,1.,1.3])

    def test_energy_margin_uses_train_only_and_ordered(self):
        z=torch.randn(50,3)
        a,b=energy_margin_fit(z,1),energy_margin_fit(z,2)
        self.assertLess(a['m_in'],a['m_out'])
        self.assertAlmostEqual(b['m_out']-b['m_in'],2*(a['m_out']-a['m_in']))
        self.assertEqual(a['fit_role'],'Train-ID initialization only')

    def test_energy_formula_matches_reference(self):
        zi=torch.randn(6,3);za=torch.randn(7,3);m={'m_in':-4.,'m_out':-.5}
        ref=F.relu(-torch.logsumexp(zi,1)+4).square().mean()+F.relu(-.5+torch.logsumexp(za,1)).square().mean()
        torch.testing.assert_close(energy_penalty(zi,za,m),ref)

    def test_energy_gradient_pushes_id_up_aux_down(self):
        zi=torch.zeros(4,3,requires_grad=True);za=torch.zeros(4,3,requires_grad=True)
        energy_penalty(zi,za,{'m_in':-3.,'m_out':-.5}).backward()
        self.assertTrue(torch.all(zi.grad<0));self.assertTrue(torch.all(za.grad>0))

    def test_uniform_prior_no_adjustment(self):
        a=prior_adjustment(torch.randn(20,3),torch.full((3,),1/3))
        torch.testing.assert_close(a,torch.zeros_like(a),atol=3e-7,rtol=0)

    def test_prior_formula_and_sign(self):
        z=torch.randn(10,3)
        ref=(z.softmax(1)/self.prior).mean(1).log()
        torch.testing.assert_close(prior_adjustment(z,self.prior),ref)
        tail=torch.tensor([[-20.,-20.,20.]])
        head=torch.tensor([[20.,-20.,-20.]])
        self.assertGreater(prior_adjustment(tail,self.prior).item(),prior_adjustment(head,self.prior).item())

    def test_stable_delta_matches_official(self):
        g=torch.linspace(-10,10,100,dtype=torch.float64)
        beta=torch.linspace(.02,5,100,dtype=torch.float64)
        ref=(beta+(beta-1)*g.exp()).clamp(.1,10).log()
        ref[:50]=ref[:50].clamp(min=0);ref[50:]=ref[50:].clamp(max=0)
        torch.testing.assert_close(calibrated_delta(beta.log(),g,50),ref)

    def test_delta_extreme_values_finite_and_detached(self):
        b=torch.tensor([-1000.,-1.,0.,1.,1000.],requires_grad=True)
        g=torch.tensor([-1000.,1000.,0.,-1000.,1000.],requires_grad=True)
        d=calibrated_delta(b,g,2)
        self.assertTrue(torch.isfinite(d).all());self.assertFalse(d.requires_grad)
        self.assertTrue(torch.all(d[:2]>=0));self.assertTrue(torch.all(d[2:]<=0))

    def test_imood_loss_and_gradients_match_official_code(self):
        y=self.y[:3]
        g=torch.linspace(-2,2,7,dtype=torch.float64,requires_grad=True)
        lg=(torch.randn(7,3,dtype=torch.float64)*.1).requires_grad_()
        za=torch.randn(4,3,dtype=torch.float64,requires_grad=True)
        p=self.prior.double()
        bce,gamma,_=imood_parts(g,lg,za,y,p)
        post=torch.cat((.8*F.one_hot(y,3).double()+.2/3,za.detach().softmax(1)))
        beta=(lg.exp().clamp(min=1e-4)*post/p).mean(1)
        gamma_ref=(beta.log()+g.detach().sigmoid().log()).relu().mean()
        delta=(beta.detach()+(beta.detach()-1)*g.detach().exp()).clamp(.1,10)
        delta=torch.cat((delta[:3].clamp(min=1),delta[3:].clamp(max=1)))
        target=torch.tensor([1.,1.,1.,0.,0.,0.,0.],dtype=torch.float64)
        bce_ref=F.binary_cross_entropy_with_logits(g-delta.log(),target)
        torch.testing.assert_close(bce,bce_ref);torch.testing.assert_close(gamma,gamma_ref)
        grads=torch.autograd.grad(bce+gamma,(g,lg),retain_graph=True)
        refs=torch.autograd.grad(bce_ref+gamma_ref,(g,lg))
        for a,b in zip(grads,refs):torch.testing.assert_close(a,b)
        self.assertIsNone(za.grad)

    def test_imood_binary_loss_does_not_train_gamma(self):
        g=torch.randn(7,requires_grad=True);lg=torch.randn(7,3,requires_grad=True)
        bce,_,_=imood_parts(g,lg,torch.randn(4,3),self.y[:3],self.prior)
        grads=torch.autograd.grad(bce,(g,lg),allow_unused=True)
        self.assertIsNotNone(grads[0]);self.assertIsNone(grads[1])

    def test_initial_parameters_identical_and_binary_zero(self):
        a=BaselineHead(self.initial,'binary');b=BaselineHead(self.initial,'imood')
        torch.testing.assert_close(a.linear.weight,b.linear.weight)
        self.assertTrue(torch.all(a.detector(self.xi)==0))
        self.assertTrue(torch.all(b.gamma(self.xi)==0))

    def test_all_arms_finite_losses_gradients_and_known_scores(self):
        for arm in ARMS:
            with self.subTest(arm=arm.name):
                model=BaselineHead(self.initial,arm.family,arm.hidden_binary)
                margins=energy_margin_fit(model(self.xi).detach(),arm.gap) if arm.family=='energy' else None
                loss,_=loss_parts(model,self.xi,self.y,self.xa,self.weights,self.prior,arm,margins)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                scores,native=head_scores(model,self.xi.numpy(),self.prior,arm,'cpu',batch_size=4)
                self.assertEqual(set(scores),set(arm.scores));self.assertEqual(native.shape,(6,))
                self.assertTrue(all(np.isfinite(v).all() for v in scores.values()))

    def test_plain_binary_matches_bce(self):
        a=BY_NAME['bindisc_bce'];m=BaselineHead(self.initial,'binary')
        _,parts=loss_parts(m,self.xi,self.y,self.xa,self.weights,self.prior,a,None)
        expected=.5*(F.softplus(-m.detector(self.xi)).mean()+F.softplus(m.detector(self.xa)).mean())
        torch.testing.assert_close(parts['detection'],expected)

    def test_prior_fit_rejects_missing_class(self):
        with self.assertRaises(ValueError):class_prior(np.array([0,1]),3)
        np.testing.assert_allclose(class_prior(np.array([0,0,1,2]),3),[.5,.25,.25])

    def test_resume_optimizer_state_exact(self):
        def step(m,opt,arm):
            opt.zero_grad(set_to_none=True)
            loss,_=loss_parts(m,self.xi,self.y,self.xa,self.weights,self.prior,arm,None)
            loss.backward();opt.step()
        for arm in (BY_NAME['bindisc_bce'],BY_NAME['imood_logit_adjust_l050']):
            m=BaselineHead(self.initial,arm.family);o=torch.optim.AdamW(m.parameters(),lr=.001)
            step(m,o,arm)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'resume.pt';torch.save(dict(model=m.state_dict(),optimizer=o.state_dict()),p)
                step(m,o,arm)
                resumed=BaselineHead(self.initial,arm.family);ro=torch.optim.AdamW(resumed.parameters(),lr=.001)
                ck=torch.load(p,weights_only=True);resumed.load_state_dict(ck['model']);ro.load_state_dict(ck['optimizer'])
                step(resumed,ro,arm)
                for x,y in zip(m.parameters(),resumed.parameters()):torch.testing.assert_close(x,y,atol=0,rtol=0)


class GeometryAndProtocolTests(unittest.TestCase):
    def fake_data(self):
        def block(prefix,names):
            return dict(features=np.ones((len(names),768),np.float32),
                        names=np.array(names,dtype='U40'),paths=np.array([f'{prefix}/{n}/{i}.jpg' for i,n in enumerate(names)]))
        ids=[f'ID{i}' for i in range(36)]
        aux=[f'Aux{i}' for i in range(8)]
        return (dict(train_id=block('ID/train',ids),train_aux=block('Train_OOD/train',aux)),
                dict(dev_threshold=block('ID/threshold',ids),dev_id=block('ID/eval',ids),
                     dev_ood=block('Train_OOD/holdout',['Barite','Molybdenite'])))

    def test_label_and_path_separation_guards(self):
        data,arrays=self.fake_data();assert_identity(data,arrays,'fold1',False)
        data['train_aux']['names'][0]='Barite'
        with self.assertRaises(RuntimeError):assert_identity(data,arrays,'fold1',False)
        data,arrays=self.fake_data();arrays['dev_id']['paths']=arrays['dev_threshold']['paths'].copy()
        with self.assertRaises(RuntimeError):assert_identity(data,arrays,'fold1',False)

    def test_actual_runner_epoch_resume_exact(self):
        from baseline_run import train_head
        def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
        def save(path,value):
            path.parent.mkdir(parents=True,exist_ok=True);torch.save(value,path)
        def write(path,value):path.write_text(json.dumps(value))
        def orders(n,names,epoch,batch,seed):
            return (np.random.default_rng(seed+epoch).permutation(n),
                    np.random.default_rng(seed+1+epoch).choice(len(names),n,replace=True))
        rt=SimpleNamespace(load_torch=lambda p:torch.load(p,weights_only=True),save_torch=save,
                           write_json=write,paired_orders=orders,digest=digest)
        class Progress:
            def __init__(self,interrupt=False):self.interrupt=interrupt
            def update(self,stage,**kwargs):
                if self.interrupt and stage=='training_epoch':raise InterruptedError('synthetic epoch1 interruption')
        initial={'linear.weight':torch.randn(3,8)*.1,'linear.bias':torch.zeros(3)}
        xi,xa=torch.randn(6,8),torch.randn(7,8)
        tensors=(xi,torch.tensor([0,1,2,0,1,2]),xa,torch.ones(3),torch.full((3,),1/3),np.array(['a']*7))
        cfg=dict(epochs=2,batch_size=6);identity=dict(teacher_seed=2027,fold='fold1')
        arm=BY_NAME['imood_logit_adjust_l050']
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            whole,_=train_head(rt,arm,tensors,initial,p/'whole',identity,None,cfg,'cpu',Progress(),0,1,None)
            with self.assertRaises(InterruptedError):
                train_head(rt,arm,tensors,initial,p/'resumed',identity,None,cfg,'cpu',Progress(True),0,1,None)
            resumed,h=train_head(rt,arm,tensors,initial,p/'resumed',identity,None,cfg,'cpu',Progress(),0,1,None)
            self.assertEqual(len(h),2)
            for x,y in zip(whole.parameters(),resumed.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_neco_components_and_maxlogit_formula(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(100,8))
        fit=fit_principal_space(x,6);z=rng.normal(size=(100,3))
        expected=np.linalg.norm(x@fit['components'][:,:2],axis=1)/np.linalg.norm(x,axis=1)*z.max(1)
        np.testing.assert_allclose(neco_scores(x,z,fit,2),expected)
        a=neco_scores(x,np.ones((100,3)),fit,2);b=neco_scores(x,np.ones((100,3)),fit,6)
        self.assertTrue(np.all(a<=b+1e-12));self.assertTrue(np.all(b<=1+1e-12))

    def test_fdbd_matches_direct_pairwise_distances(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(20,8));w=rng.normal(size=(3,8));b=rng.normal(size=3)
        mu=x.mean(0);z=x@w.T+b;expected=[]
        for h,q in zip(x,z):
            k=q.argmax()
            expected.append(sum((q[k]-q[c])/np.linalg.norm(w[k]-w[c]) for c in range(3) if c!=k)/np.linalg.norm(h-mu))
        np.testing.assert_allclose(fdbd_scores(x,w,b,mu),expected)

    def test_degenerate_geometry_refused(self):
        with self.assertRaises(ValueError):fdbd_scores(np.ones((3,8)),np.ones((3,8)),np.zeros(3),np.zeros(8))
        with self.assertRaises(ValueError):fit_principal_space(np.ones((3,8)),4)

    def test_fixed_counts_and_no_extra_class(self):
        self.assertEqual(configuration('full')['new_heads'],100)
        self.assertEqual(configuration('full')['rows'],260)
        self.assertEqual(configuration('smoke')['new_heads'],20)
        for arm in ARMS:
            m=BaselineHead({'linear.weight':torch.zeros(36,768),'linear.bias':torch.zeros(36)},arm.family,arm.hidden_binary)
            self.assertEqual(m.linear.out_features,36)  # not a 37-class Softmax
        self.assertEqual(len({a.name for a in ARMS}),10)

    def test_binary_mlp_detection_capacity_matches_ovr(self):
        initial={'linear.weight':torch.zeros(36,768),'linear.bias':torch.zeros(36)}
        m=BaselineHead(initial,'binary',True)
        self.assertEqual(sum(p.numel() for p in m.detector.parameters()),27721)
        self.assertEqual(sum(p.numel() for p in m.linear.parameters()),27684)

    def test_missing_or_duplicate_matrix_rejected(self):
        with self.assertRaises(RuntimeError):validate_matrix([],'full')

    def test_formal_roles_and_unsafe_paths_refused(self):
        with self.assertRaises(RuntimeError):assert_identity({'test_id':{}},{},'fold1')
        for path in ('/tmp/escape','../escape'):
            with self.assertRaises(ValueError):inside(Path('/tmp/safe'),path)

    def test_implementation_has_no_formal_score_loader(self):
        src=(Path(__file__).parent/'baseline_run.py').read_text()
        self.assertNotIn('allow-final-test',src)
        self.assertNotIn('final_evaluation_v1/',src)
        self.assertNotIn('outlier37',src)


if __name__=='__main__':unittest.main()
