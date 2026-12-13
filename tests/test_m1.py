import math
import unittest

import torch

from src.generator import Generator, training_step
from src.objectives import drifting_field, drifting_loss, wflow_loss, wflow_target
from src.synthetic import ring
from src.transport import projection, residuals, sinkhorn_plan


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)

    def test_m0_finite_iteration_fixture(self):
        x = torch.tensor([[0.], [.5]], dtype=torch.float64)
        y = torch.tensor([[0.], [1.]], dtype=x.dtype)
        plan = sinkhorn_plan(x, y, 1 / (2 * math.log(2)), 1)
        torch.testing.assert_close(plan, x.new_tensor([[2/7, 1/5], [3/14, 3/10]]))
        torch.testing.assert_close(projection(plan, y), x.new_tensor([[2/5], [3/5]]))
        torch.testing.assert_close(residuals(plan), x.new_tensor([1/35, 0]))

    def test_rectangular_and_permutations(self):
        x, y = torch.randn(6, 3), torch.randn(9, 3)
        i, j = torch.randperm(6), torch.randperm(9)
        plan = sinkhorn_plan(x, y, 1., 100)
        self.assertTrue((plan >= 0).all() and torch.isfinite(plan).all())
        self.assertLess(residuals(plan).max().item(), 2e-6)
        torch.testing.assert_close(plan.sum(), torch.tensor(1.))
        torch.testing.assert_close(sinkhorn_plan(x[i], y[j], 1., 100), plan[i][:, j])
        torch.testing.assert_close(drifting_field(x[i], y[j], .3), drifting_field(x, y, .3)[i])

    def test_extremes_and_invalid_settings(self):
        for b, d, eps in [(32, 2, .02), (64, 32, .25), (128, 128, 1.)]:
            x, y = torch.randn(b, d), torch.randn(b, d) + 2.
            p = sinkhorn_plan(x, y, eps, 40)
            self.assertTrue((p >= 0).all() and torch.isfinite(projection(p, y)).all())
            self.assertLess(residuals(p)[1].item(), 5e-5)
        for eps, steps in [(0, 1), (float("nan"), 10), (1, 0)]:
            with self.assertRaises(ValueError):
                sinkhorn_plan(x, y, eps, steps)
        with self.assertRaises(ValueError):
            sinkhorn_plan(x[:, :1], y, 1, 10)
        with self.assertRaises(ValueError):
            drifting_loss(x[:1], y)
        with self.assertRaises(ValueError):
            drifting_loss(x, y, (0.,))

    def test_wflow_sign_reduction_and_detachment(self):
        x = torch.randn(4, 3, requires_grad=True)
        real = torch.tensor([[4., -1., 2.]], requires_grad=True)
        reference = torch.tensor([[1., 1., 2.]], requires_grad=True)
        expected = .5 * (real - reference).expand_as(x).detach()
        target = wflow_target(x, real, reference, 2., 5, .5)
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target - x, expected)
        loss = wflow_loss(x, real, reference, 2., 5, .5)
        torch.testing.assert_close(loss, expected.square().sum(1).mean())
        loss.backward()
        torch.testing.assert_close(x.grad, -2 * expected / len(x))
        self.assertIsNone(real.grad)
        self.assertIsNone(reference.grad)
        torch.testing.assert_close(wflow_target(x, real, real, 1., 2), x)

    def test_m0_drifting_fixture(self):
        x = torch.zeros(2, 1, dtype=torch.float64)
        real = torch.ones(1, 1, dtype=x.dtype)
        torch.testing.assert_close(drifting_field(x, real, 1/math.log(2)), x + 1/3)
        # Matching indices are excluded even when other coordinates coincide.
        torch.testing.assert_close(drifting_field(x + 3, real + 3, 1/math.log(2)), x + 1/3)

    def test_normalized_drift_independent_loop_oracle(self):
        x = torch.tensor([[-1., .2], [.3, .9], [.8, -.4]], dtype=torch.float64, requires_grad=True)
        real = torch.tensor([[-.8, .1], [.4, -.5]], dtype=x.dtype, requires_grad=True)
        with torch.no_grad():
            support = torch.cat((real, x))
            dist = torch.stack([torch.stack([(a-b).norm() for b in support]) for a in x])
            scale = dist.mean() / math.sqrt(2)
            target_shift = torch.zeros_like(x)
            for temp in (.1, .3):
                kernel = (-dist / (dist.mean() * temp)).exp()
                kernel[:, len(real):].fill_diagonal_(0.)
                affinity = kernel / (kernel.sum(1)[:, None] * kernel.sum(0)).sqrt()
                field = torch.stack([sum(a[j]*a[len(real)+k]*(p-n)/scale
                                         for j, p in enumerate(real) for k, n in enumerate(x))
                                     for a in affinity])
                target_shift += field / field.square().mean().sqrt()
        loss = drifting_loss(x, real, (.1, .3))
        torch.testing.assert_close(loss, target_shift.square().mean())
        loss.backward()
        torch.testing.assert_close(x.grad, -2 * target_shift / (scale * x.numel()))
        self.assertIsNone(real.grad)
        self.assertEqual(drifting_loss(torch.zeros_like(x), torch.zeros_like(real)).item(), 0.)

    def test_mixture_and_streams(self):
        r = ring(32, .05)
        torch.testing.assert_close(r.centers[:, :2], ring(2, .25).centers)
        self.assertEqual(torch.count_nonzero(r.centers[:, 2:]), 0)
        torch.testing.assert_close(r.probabilities, torch.tensor([.95/6]*6 + [.025]*2))
        points, labels = r.sample(16000, torch.Generator().manual_seed(45))
        self.assertTrue((labels.bincount()/len(labels) - r.probabilities).abs().max() < .009)
        noise = points - r.centers[labels]
        self.assertLess(noise.mean(0).abs().max(), .012)
        self.assertLess((noise.std(0)-.35).abs().max(), .009)
        repeat, _ = r.sample(16000, torch.Generator().manual_seed(45))
        torch.testing.assert_close(points, repeat)
        independent, _ = r.sample(16000, torch.Generator().manual_seed(46))
        self.assertFalse(torch.equal(points, independent))
        with self.assertRaises(ValueError):
            ring(1, .25)

    def test_training_entrypoint(self):
        for method in ("wflow", "drifting"):
            model = Generator(8, latent_dim=7, width=12, depth=2)
            calls = []
            model.register_forward_hook(lambda m, args, out: calls.append((args[0].clone(), out.requires_grad)))
            before = model[0].weight.detach().clone()
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            real = torch.randn(9, 8)
            training_step(model, opt, method, real, torch.Generator().manual_seed(11),
                          torch.Generator().manual_seed(12))
            self.assertFalse(torch.equal(before, model[0].weight))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertEqual(len(calls), 2 if method == "wflow" else 1)
            self.assertTrue(calls[0][1])
            if method == "wflow":
                self.assertFalse(calls[1][1])
                for (actual, _), seed in zip(calls, (11, 12)):
                    expected = torch.randn(9, 7, generator=torch.Generator().manual_seed(seed))
                    torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS inaccessible")
    def test_mps_fp32_parity(self):
        x, real, ref = torch.randn(32, 8), torch.randn(27, 8), torch.randn(32, 8)
        def outputs(device):
            a = x.to(device).requires_grad_()
            b, c = real.to(device), ref.to(device)
            plan = sinkhorn_plan(a, b, .7, 40)
            wf = wflow_loss(a, b, c, .7, 40)
            dr = drifting_loss(a, b)
            return [plan, projection(plan, b), wf, dr, torch.autograd.grad(wf, a)[0],
                    torch.autograd.grad(dr, a)[0]]
        for cpu, gpu in zip(outputs("cpu"), outputs("mps")):
            torch.testing.assert_close(gpu.cpu(), cpu, atol=2e-5, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
