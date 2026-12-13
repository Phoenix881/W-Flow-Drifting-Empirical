import json
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from experiments import kth_recovery as recovery
from experiments.configuration import Job, ROOT, digest, read
from experiments.kth_v2 import sources
from experiments.registry import sha
from experiments.runner import execute
from experiments.v2_kit import verify_origin
from src.objectives import wflow_loss
from src.transport import sinkhorn_plan
from src.visual_v2.balanced import checked_plans, regression_terms


class ResidualControl(unittest.TestCase):
    def example(self):
        g = torch.Generator().manual_seed(8)
        return torch.randn(12, 2, generator=g), torch.randn(12, 2, generator=g)

    def test_retry_only_failing_plan_and_detachment(self):
        x, y = self.example()
        x.requires_grad_()
        y.requires_grad_()
        own = x.detach().clone().requires_grad_()
        plans, stats = checked_plans({"g":x}, {"g":y}, {"g":own}, {"g":1.}, .05, 80, recovery.POLICY)
        self.assertEqual(stats["g/cross"]["iterations"], 160)
        self.assertGreater(max(stats["g/cross"]["initial_l1"]), .02)
        self.assertLessEqual(max(stats["g/cross"]["marginal_l1"]), .02)
        self.assertEqual(stats["g/self"]["iterations"], 80)
        for role, support in (("cross", y), ("self", own)):
            expected = sinkhorn_plan(x, support, .05, stats["g/"+role]["iterations"])
            torch.testing.assert_close(plans["g", role], expected, rtol=0, atol=0)
        loss = regression_terms({"g":x},{"g":y},{"g":own},plans,{"g":1.},{"g":1.})["g"]
        loss.backward()
        self.assertGreater(x.grad.norm().item(), 0.)
        self.assertIsNone(y.grad)
        self.assertIsNone(own.grad)
        plans, _ = checked_plans({"g":x},{"g":y},{"g":own},{"g":1.},1.,80,recovery.POLICY)
        easy = regression_terms({"g":x},{"g":y},{"g":own},plans,{"g":1.},{"g":1.})["g"]
        torch.testing.assert_close(easy, wflow_loss(x, y, own, 1., 80), rtol=0, atol=0)

    def test_hard_cap_and_nonfinite_stop(self):
        x, y = self.example()
        def solve():
            return checked_plans({"g":x},{"g":y},{"g":x},{"g":1.},.05,80,
                                 dict(marginal_l1=.02,max_iterations=80))
        with self.assertRaisesRegex(FloatingPointError, "g/cross.*cap"):
            solve()
        y.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "Nonfinite g/cross"):
            solve()


class RecoveryFork(unittest.TestCase):
    def test_original_commit_tail_environment_and_resume(self):
        folder = Path(os.environ.get("KTH_DIAGNOSTICS", ROOT/"KTH-V2-failure-diagnostics"))/"failed-run"
        if not folder.is_dir():
            self.skipTest("Original M6 diagnostics are not in this extraction")
        src = sources()
        c = dict(read(folder/"config.json"), source_revision=digest(src),
                 recovery_origin=recovery.ORIGIN, sinkhorn_policy=recovery.POLICY)
        job = Job(c, "production", 0, digest(c))
        old = read(folder/"manifest.json")
        with patch.object(recovery, "environment", return_value=dict(old["environment"], python="different")):
            with self.assertRaisesRegex(ValueError, "original training environment"):
                recovery.inspect_parent(folder, c)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(recovery, "environment", return_value=old["environment"]),
                  patch("experiments.kth.environment", return_value=old["environment"]),
                  patch("experiments.runner.environment", return_value=old["environment"])):
                m = recovery.fork(root, job, src, folder)
                dest = root/job.id
                self.assertEqual(m, recovery.fork(root, job, src, folder))
                self.assertEqual(m["elapsed"]["wall_seconds"], old["elapsed"]["wall_seconds"])
                frozen = (folder/"metrics.jsonl").read_bytes()
                committed = (dest/"metrics.jsonl").read_bytes()
                self.assertEqual(frozen, committed+(dest/"parent-uncommitted.jsonl").read_bytes())
                self.assertEqual(len(committed), old["committed_bytes"])
                with ZipFile(BytesIO(), "w") as archive:
                    checks = {}
                    for name in ("parent-manifest.json","parent-config.json","parent-uncommitted.jsonl"):
                        entry = job.id+"/"+name
                        archive.write(dest/name, entry)
                        checks[entry] = sha(dest/name)
                    verify_origin(job.id,c,m,committed,checks,archive)
                    with self.assertRaisesRegex(ValueError,"frozen failed attempt"):
                        verify_origin(job.id,c,m,b"!"+committed[1:],checks,archive)
                a = torch.load(folder/"latest.pt", map_location="cpu", weights_only=True)
                b = torch.load(dest/"latest.pt", map_location="cpu", weights_only=True)
                torch.testing.assert_close(a["task"], b["task"], rtol=0, atol=0)
                self.assertEqual(b["run_id"], job.id)
                self.assertEqual(b["step"], 3000)
                # Exercise the real runner's first restore, checkpoint, interruption and second restore.
                # The stand-in avoids a GPU update in this transaction test.
                class Task:
                    def restore(self, state):
                        self.saved = state
                    def state(self):
                        return self.saved
                    def resources(self):
                        return {}
                    def train(self, step):
                        return {"global_step": step}
                for stop in (3001, 3002):
                    status = execute(root,job,m,lambda s: ("interrupted","fixture") if s >= stop else None,
                                     0,lambda c:Task())
                    self.assertEqual((status,m["completed_steps"]),("interrupted",stop))
                appended = (dest/"metrics.jsonl").read_bytes()[len(committed):].splitlines()
                self.assertEqual([json.loads(row)["step"] for row in appended], [3001,3002])
                self.assertTrue(all(json.loads(row)["run_id"] == job.id for row in appended))
        self.assertTrue(all(sha(folder/k) == v for k,v in recovery.FILES.items()))
