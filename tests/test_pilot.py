import unittest

import torch

from experiments.m1_pilot import metrics
from src.synthetic import ring


class PilotMetricsTests(unittest.TestCase):
    def test_identity_and_missing_mode(self):
        mixture = ring(2, .25)
        real = mixture.centers.clone()
        directions = torch.eye(2)
        identity = metrics(real, real, mixture, directions)
        for name in ("sliced_w1", "tv", "rejected", "mean_nearest_distance"):
            self.assertEqual(identity[name], 0.)
        generated = real.clone()
        generated[-1] = real[0]
        changed = metrics(generated, real, mixture, directions)
        self.assertEqual(changed["tv"], .125)
        self.assertEqual(changed["mass"][0], .25)
        self.assertEqual(changed["mass"][-1], 0.)
        self.assertGreater(changed["sliced_w1"], 0.)

    def test_rejection_leaves_primary_denominator_intact(self):
        mixture = ring(2, .25)
        generated = mixture.centers.clone()
        generated[0] = torch.tensor([200., 0.])
        result = metrics(generated, mixture.centers, mixture, torch.eye(2))
        self.assertEqual(result["rejected"], .125)
        self.assertEqual(result["mass"], [.125]*8)
