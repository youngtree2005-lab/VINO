"""CPU checks of the E-H controls, parameter assignments and loss."""
import unittest

import torch
from torch import nn

from ablations import EPS, LABELS, NEW_GROUPS, parameter_block, rates, steps_for, tversky_loss
from models import optimizer


class Controls(unittest.TestCase):
    def test_single_changes(self):
        self.assertEqual([steps_for(g) for g in "DEFGH"], [20000,40000,20000,20000,20000])
        baseline = dict(encoder=5e-5, decoder=.001, head=.001)
        for g in "DEH":
            self.assertEqual(rates(g), baseline)
        self.assertEqual(rates("F"), {**baseline, "decoder":5e-4})
        self.assertEqual(rates("G"), {**baseline, "encoder":1e-4})

    def test_parameter_groups_and_schedule(self):
        m = nn.Module()
        m.backbone = nn.Module()
        m.backbone.tokenizer = nn.Linear(3, 5)
        m.backbone.decoder = nn.Linear(5, 11)
        m.head = nn.Linear(11, 10)
        for group in "D" + NEW_GROUPS:
            m.group = group
            opt, sched = optimizer(m, steps_for(group))
            params = [(id(p), h) for h in opt.param_groups for p in h["params"]]
            self.assertEqual(len(params),len(dict(m.named_parameters())))
            self.assertEqual(sched.total_steps, steps_for(group))
            for name, param in m.named_parameters():
                h = dict(params)[id(param)]
                self.assertAlmostEqual(h["max_lr"], rates(group)[parameter_block(name)])
                self.assertAlmostEqual(h["lr"], h["max_lr"]/10)
                self.assertEqual(h["weight_decay"], .1 if param.ndim > 1 else 0.)
                if name.startswith("head."):
                    self.assertEqual(h["max_lr"], .001)
                elif name.startswith("backbone.decoder."):
                    self.assertEqual(h["max_lr"], .0005 if group=="F" else .001)
                else:
                    self.assertEqual(h["max_lr"], .0001 if group=="G" else .00005)

    def test_tversky_formula_and_gradients(self):
        self.assertEqual(LABELS[4:6], ("pinch_pull","hook_turn"))
        # One GT point, one background point and an ignored point per case.
        for cls, alpha in ((5,.7),(6,.3),(2,.5)):
            logits = torch.full((3,10), -80.)
            logits[:,0] = torch.tensor([.2,.6,.05]).log()
            logits[:,cls] = torch.tensor([.8,.4,.95]).log()
            logits.requires_grad_()
            loss = tversky_loss(logits, torch.tensor([cls,0,-1]))
            expected = 1 - (.8 + EPS) / (.8 + alpha*.4 + (1-alpha)*.2 + EPS)
            self.assertAlmostEqual(loss.item(), expected, places=6)
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertTrue((logits.grad[2]==0).all())
            self.assertLess(logits.grad[0,cls].item(),0)
            self.assertGreater(logits.grad[1,cls].item(),0)

    def test_empty_foreground(self):
        x = torch.randn(4,10, requires_grad=True)
        v = tversky_loss(x, torch.tensor([0,-1,0,-1]))
        self.assertEqual(v.item(),0.)
        v.backward()
        self.assertTrue((x.grad==0).all())

    def test_present_class_average(self):
        x = torch.randn(7,10)
        y = torch.tensor([0,5,5,6,6,0,-1])
        ref = []
        for cls, alpha in ((5,.7),(6,.3)):
            p = x.softmax(1)[:,cls]
            tp = p[y==cls].sum()
            fp = p[(y!=cls)&(y>=0)].sum()
            fn = (1-p[y==cls]).sum()
            ref.append(1-(tp+EPS)/(tp+alpha*fp+(1-alpha)*fn+EPS))
        torch.testing.assert_close(tversky_loss(x,y),torch.stack(ref).mean())


if __name__ == "__main__":
    unittest.main()
