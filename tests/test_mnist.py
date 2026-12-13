"""Cheap offline adapter contracts; artificial images here are test fixtures only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import mnist
from experiments.configuration import Job, digest
from experiments.runner import execute
from src.mnist.data import Partition, indices
from src.mnist.evaluation import frechet, mass_summary
from src.mnist.inference import generate, load_generator
from src.mnist.models import DigitReader, Generator, representation
from src.mnist.task import MnistTask, check_device
from src.objectives import drifting_loss, wflow_loss


class VisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_splits_sampler_reference(self):
        labels = torch.arange(10).repeat(510)
        train, val = indices(labels)
        self.assertEqual(len(set(train.tolist()) & set(val.tolist())),0)
        self.assertEqual(len(torch.cat((train,val)).unique()),len(labels))
        torch.testing.assert_close(val,indices(labels)[1])
        pixels = labels[:,None,None].expand(-1,28,28).byte()
        part = Partition(pixels[train], labels[train])
        rng = torch.Generator().manual_seed(44)
        prior = torch.tensor([.4]+[0.]*8+[.6])
        x,y = part.draw(8000,prior,rng)
        self.assertLess(abs(float((y==0).float().mean())-.4),.025)
        torch.testing.assert_close((x[:,0,0,0]*255).long(),y)
        ref = part.balanced_reference(200,rng)
        torch.testing.assert_close(part.labels[ref].bincount(),torch.full((10,),20))
        self.assertEqual(len(ref.unique()),100)

    def test_feature_regression_gradients(self):
        for objective in ("wflow","drifting"):
            model = Generator()
            z = torch.randn(6,64)
            image = model(z)
            self.assertEqual(image.shape,(6,1,28,28))
            self.assertTrue(((image>=0)&(image<=1)).all())
            query = representation(image)
            real = representation(torch.rand_like(image)).requires_grad_()
            reference = representation(model(torch.randn_like(z))).detach().requires_grad_()
            loss = (wflow_loss(query,real,reference,.01,15) if objective=="wflow"
                    else drifting_loss(query,real))
            loss.backward()
            self.assertIsNone(real.grad)
            self.assertIsNone(reference.grad)
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
            self.assertGreater(model.network[0].weight.grad.abs().sum().item(),0.)

    @unittest.skipUnless(torch.backends.mps.is_available(),"direct MPS access required")
    def test_visual_mps_parity(self):
        cpu = Generator()
        gpu = Generator().to("mps")
        gpu.load_state_dict(cpu.state_dict())
        noise = torch.randn(8,64)
        def values(model,z):
            image = model(z)
            loss = representation(image).square().sum(dim=1).mean()
            return image.detach().cpu(),torch.autograd.grad(loss,z)[0].cpu()
        expected = values(cpu,noise.requires_grad_())
        actual = values(gpu,noise.detach().to("mps").requires_grad_())
        for a,b in zip(expected,actual):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)

    def test_metrics_and_device_failure(self):
        features = torch.randn(128,8)
        self.assertAlmostEqual(frechet(features,features),0.,places=8)
        self.assertAlmostEqual(frechet(features,features+1),8.,places=5)
        logits = torch.zeros(20,10)
        logits[:5,3]=30
        result = mass_summary(logits,torch.full((10,),.1,dtype=torch.float64))
        self.assertEqual(result["rejected_fraction"],.75)
        self.assertEqual(result["mass_among_accepted"][3],1.)
        self.assertEqual(result["accepted_mass_all_draws"][3],.25)
        self.assertAlmostEqual(result["tv_to_target"],.8)
        with patch("torch.backends.mps.is_available",return_value=False),self.assertRaises(RuntimeError):
            check_device("mps")

    def test_interruption_recovery_and_heldout_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = torch.arange(10).repeat(6).byte()
            pixels = torch.randint(256,(len(labels),28,28),dtype=torch.uint8)
            torch.save(dict(images=pixels,labels=labels,train=torch.arange(40),validation=torch.arange(40,60),
                            test_images=pixels.flip(1),test_labels=labels),root/"dataset.pt")
            torch.save(DigitReader().state_dict(),root/"reader.pt")
            assets = {"calibration_median_half_squared":.1}
            for base in mnist.jobs("cpu","production",assets):
                config = dict(base.config,steps=4,retained_steps=[2,4],evaluate_every=2,diagnose_every=2,
                              periodic_samples=20,final_samples=20,report_samples=20,checkpoint_every=1,batch=4)
                job = Job(config,"test",0,digest(config))
                def factory(c):
                    return MnistTask(c,root)
                def run(folder,stop):
                    folder.mkdir(exist_ok=True)
                    m = mnist.register(folder,job)
                    return execute(folder,job,m,stop,0,factory)
                a,b = root/"control",root/"resume"
                self.assertEqual(run(a,lambda s:None),"completed")
                self.assertEqual(run(b,lambda s:("interrupted","fixture") if s==1 else None),"interrupted")
                self.assertEqual(run(b,lambda s:None),"completed")
                path = b/job.id
                self.assertEqual(run(b,lambda s:None),"completed")
                weights = lambda d:load_generator(d/job.id/"latest.pt").state_dict()
                for k,v in weights(a).items():
                    self.assertTrue(torch.equal(v,weights(b)[k]))
                with patch.object(mnist,"CACHE",root):
                    manifest = json.loads((path/"manifest.json").read_text())
                    result = mnist.report(path,job,manifest)
                    self.assertEqual(result["result"]["split"],"test")
                    self.assertEqual(result["result"]["reference_counts"],[2]*10)
                    self.assertEqual(result,mnist.report(path,job,manifest))
                portable = load_generator(path/"generator.pt")
                torch.testing.assert_close(generate(portable,9,10),generate(load_generator(path/"latest.pt"),9,10))
