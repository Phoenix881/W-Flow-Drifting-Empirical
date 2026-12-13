"""Cheap CPU recovery fixtures plus a direct-MPS checkpoint smoke when available."""
import csv
import errno
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.aggregate import aggregate, committed, select
from experiments.configuration import job, read, resolve, suite
from experiments.evaluate_checkpoint import score
from experiments.evaluation import ModeCounts, stream
from experiments.m1_pilot import metrics
from experiments.registry import atomic, compatible_environment, lock, observed_status, register, save, sha
from experiments.run import main
from experiments.runner import execute
from experiments.synthetic_task import SyntheticTask
from src.synthetic import ring


def tiny(**changes):
    return job(dict(phase="smoke", tag="regression", steps=6, width=12, depth=2, batch=8, latent_dim=6,
                    first_eval=2, checkpoint_every=2, evaluate_every=4, diagnose_every=2,
                    periodic_samples=24, final_samples=32, gallery_size=4, chunk=8, projections=4) | changes)


def keep_going(step):
    return None


def interrupt(step):
    if step == 3:
        return "interrupted","test stop"


def records(path):
    m = read(path/"manifest.json")
    return list(committed(path/"metrics.jsonl",m))


class Infrastructure(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_job(self, root, j, stop=keep_going, factory=None, retries=1):
        with lock(root):
            m = register(root,j)
            return execute(root,j,m,stop,retries,factory)

    def test_resolution_defaults_ids_queues_and_dry_run(self):
        a = tiny()
        self.assertEqual(a.id,job(dict(reversed(list(a.config.items())))).id)
        self.assertNotEqual(a.id,tiny(seed_id=42).id)
        self.assertNotEqual(a.id,tiny(tag="rerun").id)
        for change in [dict(unknown=True),dict(evaluate_every=0),dict(objective={"temperatures":[.1]}),
                       dict(seed_id=True),dict(lr=float("nan")),dict(minority_mass=1e-90),
                       dict(method="drifting",objective={"temperatures":[]})]:
            with self.assertRaises(ValueError):
                resolve(change)
        suite_jobs = suite("m3-core")
        self.assertEqual([sum(j.group==g for j in suite_jobs) for g in ("S1","S2","S3")],[24,18,12])
        self.assertEqual(54,len({j.id for j in suite_jobs}))
        for a,b in zip(suite_jobs[::2],suite_jobs[1::2]):
            self.assertNotEqual(a.config["method"],b.config["method"])
            self.assertEqual(a.config["rng_seeds"],b.config["rng_seeds"])
            self.assertEqual(len(set(a.config["rng_seeds"].values())),len(a.config["rng_seeds"]))
        root = self.root/"uncreated"
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["dry-run","--suite","m3-pilot","--root",str(root)]),0)
        self.assertEqual(json.loads(stdout.getvalue())["counts"],{"pending":10})
        self.assertFalse(root.exists())

    def test_atomic_failure_and_lock(self):
        path = self.root/"latest.pt"
        path.write_bytes(b"valid")
        def broken(f):
            f.write(b"partial")
            raise OSError("write failed")
        with self.assertRaises(OSError):
            atomic(path,broken)
        self.assertEqual(path.read_bytes(),b"valid")
        self.assertTrue(compatible_environment({"hardware":"arm64"}, {"hardware":"arm64 Apple M4"}))
        self.assertFalse(compatible_environment({"hardware":"arm64 Apple M1"}, {"hardware":"arm64 Apple M4"}))
        with lock(self.root), self.assertRaises(RuntimeError), lock(self.root):
            pass

    def compare_resume(self, device):
        for method in ("drifting","wflow"):
            j = tiny(device=device,method=method)
            base, split = self.root/"base", self.root/"split"
            self.assertEqual(self.run_job(base,j),"completed")
            self.assertEqual(self.run_job(split,j,interrupt),"interrupted")
            path = split/j.id
            self.assertEqual(read(path/"manifest.json")["completed_steps"],3)
            # A hard exit can leave live but uncommitted rows after the checkpoint.
            with (path/"metrics.jsonl").open("ab") as log:
                log.write(b'{"step":4')
            self.assertEqual(self.run_job(split,j),"completed")
            self.assertEqual((path/"uncommitted-attempt-2.jsonl").read_bytes(),b'{"step":4')
            states = [torch.load(root/j.id/"latest.pt",map_location="cpu",weights_only=True)["task"]
                      for root in (base,split)]
            def same(left,right):
                if isinstance(left,torch.Tensor):
                    torch.testing.assert_close(left,right,rtol=0 if device=="cpu" else 2e-4,
                                               atol=0 if device=="cpu" else 2e-5)
                elif isinstance(left,(dict,list,tuple)):
                    for k in (left if isinstance(left,dict) else range(len(left))):
                        same(left[k],right[k])
                else:
                    self.assertEqual(left,right)
            same(*states)
            a,b = records(base/j.id),records(split/j.id)
            self.assertEqual([(r["step"],r["kind"]) for r in a],[(r["step"],r["kind"]) for r in b])
            for x,y in zip(a,b):
                if x["kind"]=="train":
                    self.assertEqual(x["real_counts"],y["real_counts"])
                    self.assertEqual(sum(x["real_counts"]),j.config["batch"])
                    self.assertEqual(x["missing_batch_fractions"],y["missing_batch_fractions"])
                    self.assertAlmostEqual(x["loss"],y["loss"],places=7 if device=="cpu" else 4)
                if x["kind"]=="evaluation":
                    if device=="cpu":
                        for field in ("generated","reference","gallery_xy","control"):
                            self.assertEqual(x[field],y[field])
                    else:
                        same(torch.tensor(x["gallery_xy"]),torch.tensor(y["gallery_xy"]))
            before = {p:sha(p) for p in path.iterdir() if p.is_file()}
            self.assertEqual(self.run_job(split,j),"completed")
            self.assertEqual(before,{p:sha(p) for p in before})
            self.assertEqual(read(path/"manifest.json")["attempt"],2)

    def test_exact_cpu_resume(self):
        self.compare_resume("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(),"direct MPS access required")
    def test_mps_resume(self):
        self.compare_resume("mps")

    def test_evaluation_independent_and_matches_m1(self):
        j = tiny(dimension=2)
        c = j.config
        a,b = SyntheticTask(c),SyntheticTask(c)
        a.train(1)
        x = a.evaluate(24)
        self.assertEqual(a.evaluate(24)["gallery_xy"],x["gallery_xy"])
        self.assertEqual(a.train(2), (b.train(1), b.train(2))[1])
        for p,q in zip(a.model.parameters(),b.model.parameters()):
            self.assertTrue(torch.equal(p,q))
        mixture = ring(2,.01)
        points = torch.cat((mixture.centers[:7],mixture.centers[:1],torch.zeros(1,2)))
        counts = ModeCounts(mixture)
        counts.add(points)
        s = counts.summary()
        dirs = torch.eye(2)
        old = metrics(points,points,mixture,dirs)
        self.assertAlmostEqual(old["tv"],s["tv"],places=6)
        self.assertEqual(s["accepted"],8)
        self.assertEqual(s["gated_counts"][-1],0)
        self.assertAlmostEqual(sum(s["gated_mass"]),1)
        self.assertEqual(s["minority"][1]["wilson95"][0],0.)
        # Reconstruct the evaluator's draws and compare its SW1 and mass with M1.
        model = SyntheticTask(c)
        ev = model.evaluate(24)
        zr,rr = stream(c,"evaluation_latent"),stream(c,"evaluation_data")
        with torch.no_grad():
            fake = torch.cat([model.model(torch.randn(8,c["latent_dim"],generator=zr)) for _ in range(3)])
        real = torch.cat([model.target.sample(8,rr)[0] for _ in range(3)])
        angle = torch.arange(c["projections"])*torch.pi/c["projections"]
        old = metrics(fake,real,model.target,torch.stack((angle.cos(),angle.sin())))
        self.assertAlmostEqual(old["sliced_w1"],ev["generated"]["sliced_w1"],places=6)
        self.assertEqual(ev["generated"]["gated_mass"],None)

    def test_stale_owner_resume_by_id_and_checkpoint_scoring(self):
        j = tiny()
        self.assertEqual(self.run_job(self.root,j,interrupt),"interrupted")
        path = self.root/j.id
        m = read(path/"manifest.json")
        m.update(status="running",owner_pid=999999)
        m["history"][-1]["status"] = "running"
        save(path/"manifest.json",m)
        self.assertEqual(observed_status(self.root,m),"interrupted")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["resume",j.id,"--root",str(self.root)]),0)
        m = read(path/"manifest.json")
        self.assertIn("writer exited",m["history"][0]["reason"])
        out = self.root/"offline.json"
        score(path,j.config["steps"],out)
        final = next(r for r in records(path) if r["step"]==j.config["steps"] and r["kind"]=="evaluation")
        self.assertEqual(read(out)["metrics"]["generated"],final["generated"])
        with self.assertRaises(ValueError):
            score(path,2,out)
        with (path/"metrics.jsonl").open("r+b") as f:
            f.write(b"!")
        with self.assertRaisesRegex(ValueError,"damaged artifacts"):
            self.run_job(self.root,j)

    def test_reject_incompatible_and_do_not_restart(self):
        j = tiny()
        self.run_job(self.root,j,interrupt)
        path = self.root/j.id
        cp = torch.load(path/"latest.pt",weights_only=True)
        cp["config"]["lr"] *= 2
        torch.save(cp,path/"latest.pt")
        self.assertEqual(self.run_job(self.root,j),"failed")
        m = read(path/"manifest.json")
        self.assertIn("Incompatible checkpoint",m["error"])
        self.assertEqual(m["completed_steps"],3)
        self.assertEqual(self.run_job(self.root,j),"failed")
        self.assertEqual(m,read(path/"manifest.json"))

    def test_bounded_retry_numerical_failure_and_timeout(self):
        for always,retries in ((False,2),(True,1)):
            state = []
            class Flaky(SyntheticTask):
                def train(self,step):
                    if step==3 and (always or not state):
                        state.append(step)
                        raise OSError(errno.EAGAIN,"temporarily unavailable")
                    return super().train(step)
            j = tiny(tag=str(always))
            self.assertEqual(self.run_job(self.root,j,factory=Flaky,retries=retries),"failed" if always else "completed")
            m = read(self.root/j.id/"manifest.json")
            self.assertEqual(m["attempt"],2)
            self.assertEqual(m["history"][0]["status"],"failed")
        j = tiny()
        with patch("experiments.synthetic_task.training_step",return_value=torch.tensor(float("nan"))):
            self.assertEqual(self.run_job(self.root,j),"failed")
        m = read(self.root/j.id/"manifest.json")
        self.assertIn("Nonfinite",m["error"])
        self.assertEqual(m["attempt"],1)
        self.assertEqual(self.run_job(self.root,tiny(run_seconds=1e-9)),"timed_out")

    def test_deadline_stops_queue_and_offline_selection(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = main(["run","--suite","smoke","--root",str(self.root),"--deadline","2000-01-01T00:00:00+00:00"])
        self.assertEqual(rc,1)
        self.assertEqual([read(p)["status"] for p in self.root.glob("*/manifest.json")],["pending"]*2)
        good,halt,fail,missing = [tiny(tag=tag) for tag in ("good","halt","fail","missing")]
        self.run_job(self.root,good)
        self.run_job(self.root,halt,lambda s:("stopped","queue budget") if s==1 else None)
        with patch.object(SyntheticTask,"train",side_effect=ValueError("injected failure")):
            self.run_job(self.root,fail)
        out = self.root/"report"
        aggregate(self.root,out,[good,halt,fail,missing],[("step",2),("step",9),("real_observations",16)])
        def rows(name):
            with (out/name).open() as f:
                return list(csv.DictReader(f))
        self.assertEqual({r["status"] for r in rows("runs.csv")},{"completed","stopped","failed","unregistered"})
        self.assertEqual({r["id"] for r in rows("curves.csv")},{good.id})
        self.assertEqual([r["available"] for r in rows("budgets.csv")[:3]],["True","False","True"])
        self.assertEqual(len(rows("modes.csv")),8)
        curve = [{"training_seconds":1.},{"training_seconds":3.}]
        self.assertEqual(select(curve,"training_seconds",2.4),curve[0])
        self.assertIsNone(select(curve,"training_seconds",4.))
