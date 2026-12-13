"""Offline KTH tests. The artificial videos below only exercise implementation contracts."""
import tempfile
import unittest
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

from experiments.configuration import ROOT, read
from experiments.kth import parent_state, register, resolve
from experiments.registry import save
from experiments.runner import execute
from src.kth.data import Clips, SUBJECTS, annotations, decode, windows
from src.kth.evaluation import Reader, gif, rng, temporal
from src.kth.model import VideoGenerator, generate, load_generator, place_sprite, representation
from src.kth.task import VideoTask
from src.objectives import wflow_loss, drifting_loss


class VideoContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_numbered_video_and_intervals(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"numbered.avi"
            pixels = np.broadcast_to(np.arange(66,dtype=np.uint8)[:,None,None],(66,120,160))
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-f","rawvideo","-pix_fmt","gray",
                            "-s","160x120","-r","25","-i","pipe:0","-c:v","ffv1",str(path)],
                           input=pixels.tobytes(),check=True)
            clips = decode(path)
            np.testing.assert_array_equal(clips[:,32,32],np.arange(66))
            self.assertEqual(list(windows([(2,34),(32,120)],len(clips))),[(0,1),(1,32)])
            self.assertEqual(clips[1:32:2,32,32].tolist(),list(range(1,32,2)))
        self.assertEqual(len(set.union(*(set(v) for v in SUBJECTS.values()))),25)
        self.assertEqual(sum(map(len,SUBJECTS.values())),25)
        self.assertEqual(annotations("person13_handclapping_d3 *missing*"),{"person13_handclapping_d3":[]})

    def test_motion_geometry_and_controls(self):
        x = torch.randn(3,8,32,32,dtype=torch.float64,requires_grad=True)
        direction = torch.randn_like(x)
        def scalar(z):
            return representation(z,"foreground-motion").square().sum()
        grad, = torch.autograd.grad(scalar(x),x)
        finite = (scalar(x+1e-7*direction)-scalar(x-1e-7*direction))/2e-7
        torch.testing.assert_close((grad*direction).sum(),finite,rtol=2e-5,atol=2e-7)
        with self.assertRaises(ValueError):
            representation(x,"invalid")
        ramp = torch.arange(8).reshape(1,8,1,1).expand(1,8,32,32).float()/8
        self.assertEqual(float(temporal(ramp)[0,3]),0.)
        self.assertEqual(float(temporal(ramp[:,:1].expand_as(ramp))[0,2]),0.)
        self.assertGreater(float(temporal(ramp[:,[3,0,7,2,5,1,4,6]])[0,3]),.2)

    def test_sprite_resampling_matches_bilinear(self):
        x,y = [torch.randn(2,9,dtype=torch.float64,requires_grad=True) for _ in range(2)]
        sprite = torch.randn(2,2,5,6,dtype=torch.float64,requires_grad=True)
        xx,yy = torch.broadcast_tensors(x[:,None,:],y[:,:,None])
        reference = torch.nn.functional.grid_sample(sprite,torch.stack((xx,yy),-1),align_corners=True)
        actual = place_sprite(sprite,x,y)
        torch.testing.assert_close(actual,reference)
        for a,b in zip(torch.autograd.grad(actual.sum(),(sprite,x,y)),
                       torch.autograd.grad(reference.sum(),(sprite,x,y))):
            torch.testing.assert_close(a,b)

    def test_both_generators_and_losses(self):
        for size,t in ((32,8),(64,16)):
            generator = VideoGenerator(size,t)
            z = torch.randn(3,64)
            clip = generator(z)
            self.assertEqual(clip.shape,(3,t,size,size))
            self.assertTrue(((clip>=0)&(clip<=1)).all())
            for method in ("wflow","drifting"):
                generator.zero_grad()
                x = representation(generator(z),"pixels-motion")
                y = torch.rand_like(x,requires_grad=True)
                ref = torch.randn_like(x,requires_grad=True)
                loss = wflow_loss(x,y,ref,1.,10) if method=="wflow" else drifting_loss(x,y)
                loss.backward()
                self.assertIsNone(y.grad)
                self.assertIsNone(ref.grad)
                self.assertGreater(float(generator.temporal.weight.grad.abs().sum()),0.)

    def test_save_resume_and_budget_extension(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            meta = []
            for split in SUBJECTS:
                for a in range(6):
                    for k in range(8):
                        meta.append(dict(split=split,action=a,recording=f"{split}-{a}",start=31*k))
            save(root/"clips.json",meta)
            np.random.default_rng(98).integers(256,size=(len(meta),16,64,64),dtype=np.uint8).tofile(root/"clips.bin")
            data = Clips(32,root)
            ids,labels = data.draw("train",12000,rng(14))
            self.assertLess(float((labels.bincount()/12000-1/6).abs().max()),.02)
            self.assertTrue(all(data.meta[i]["split"]=="train" for i in ids))
            reader = Reader(data)
            settings = read(ROOT/"configs/kth.json")
            settings["batch"]=4
            settings["validation_samples"]=12
            settings["production"].update(size=32,frames=8,budgets=[12,24],checkpoint=2,gallery=4)
            jobs = list(resolve(settings,"production","cpu","pixels-motion",{},1.,{},24))
            for job in jobs:
                c = job.config
                m = register(root,job,{})
                def factory(c):
                    return VideoTask(c,data,reader,root/job.id,parent_state(root,c))
                if not c["offset"]:
                    self.assertEqual(execute(root,job,m,lambda s:("interrupted","test") if s==2 else None,
                                             0,factory),"interrupted")
                self.assertEqual(execute(root,job,m,lambda s:None,0,factory),"completed")
                if c["offset"]:
                    expected = VideoTask(c,data,reader,root/job.id)
                    for i in range(1,25):
                        expected.train(i)
                    restored = load_generator(root/job.id/"step-12.pt")
                    for key,value in expected.model.state_dict().items():
                        self.assertTrue(torch.equal(value,restored.state_dict()[key]))
                    self.assertTrue((root/job.id/"clips-000024.gif").exists())
                    self.assertEqual(generate(restored,3,99).shape,(3,8,32,32))

    @unittest.skipUnless(torch.backends.mps.is_available(),"MPS access required")
    def test_mps_generator_parity(self):
        for s,t in ((32,8),(64,16)):
            model = VideoGenerator(s,t)
            z = torch.randn(2,64)
            cpu = model(z).detach()
            gpu = model.to("mps")(z.to("mps")).cpu()
            torch.testing.assert_close(gpu,cpu,atol=2e-5,rtol=2e-4)
