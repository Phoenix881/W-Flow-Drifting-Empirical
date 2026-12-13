"""Drive the production CLI and verify a two-stage export using only tiny artificial clips."""
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import kth
from experiments.configuration import read
from experiments.kth_audit import audit
from experiments.registry import save,sha
from src.kth.data import Clips,SUBJECTS


class VideoHandoff(unittest.TestCase):
    def test_train_extend_skip_export_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root/"runs"
            meta = [dict(split=s,action=a,scenario=1,recording=f"{s}-{a}",start=31*i)
                    for s in SUBJECTS for a in range(6) for i in range(6)]
            save(root/"clips.json",meta)
            x = np.random.default_rng(19).integers(0,256,(len(meta),16,64,64),dtype=np.uint8)
            x.tofile(root/"clips.bin")
            assets = dict(counts={s:[6]*6 for s in SUBJECTS},
                          files={k:sha(root/k) for k in ("clips.bin","clips.json")})
            save(root/"prepared.json",assets)
            settings = read(kth.CONFIG)
            settings.update(batch=3,report_samples=12,validation_samples=12)
            settings["production"].update(size=32,frames=8,budgets=[16,32],gallery=8,checkpoint=4)
            save(root/"settings.json",settings)
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.multiple(kth,RUNS=runs,CACHE=root,CONFIG=root/"settings.json",
                                    prepare=lambda:assets,Clips=lambda size:Clips(size,root)))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                for cmd,budget in (("train",16),("train",32),("evaluate",32),("export",32)):
                    with patch("sys.argv",["kth",cmd,"--device","cpu","--budget",str(budget)]):
                        kth.main()
            for m in runs.glob("*/manifest.json"):
                self.assertEqual(read(m)["attempt"],1)
            archives = sorted(runs.glob("*.zip"),key=lambda p:p.stat().st_size)
            self.assertEqual(len(archives),2)
            report = audit(archives[-1])
            self.assertEqual(sorted(r["target"] for r in report["runs"]),[16,16,32,32])
            with zipfile.ZipFile(archives[-1]) as z:
                comp = json.loads(z.read("comparison.json"))
                self.assertEqual(comp["validation"]["wflow"][-1]["global_step"],32)
                self.assertIn("evaluator.pt",z.namelist())
