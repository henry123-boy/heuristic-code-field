import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent/"assets/search")]
from retain import retain, digest, save
import plan
import policy


class RetainTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old=Path(tmp.name)/"old"
        self.work=Path(tmp.name)/"new"
        for root in (self.work,self.old):
            root.mkdir()
            (root/"models").mkdir()
            save(root/"experiment.json",dict(scene="fixture",format="v1",counts={},history="fresh",
                                              caps=[1000,5000],renderer_sha256="abc"))
            save(root/"train-source.json",dict(split="train",dataset_sha256="xyz"))
        m=self.old/"models"/"existing"
        m.mkdir(parents=True)
        self.source=m/"world.py"
        self.source.write_bytes(b"fixture")
        save(m/"freeze.json",dict(model="existing",cap_B=5000,renderer_sha256="abc",
                                  bytes=7,sha256=digest(self.source)))
        save(self.old/"plan.lock.json",dict(strict=True,contract=digest(self.old/"experiment.json"),
             models={"existing":dict(cap_B=5000,freeze=digest(m/"freeze.json"))}))

    def test_keeps_previous_control_without_losing_the_default(self):
        retain(self.work,self.old,["existing"])
        self.addCleanup(os.chdir,os.getcwd())
        os.chdir(self.work)
        controls=plan.controls([1000,5000])
        self.assertEqual(set(controls),{"B1000","A5000"})
        self.assertEqual(controls["A5000"],json.loads(Path("models/A5000/fit.json").read_text())["spec"])
        pilots=plan.pilots([1000,5000])
        self.assertIn("B5000",pilots)
        rows=[dict(v,name=k,psnr=100 if k=="A5000" else 12,bytes=5) for k,v in (pilots|controls).items()]
        actions=policy.propose(rows)
        self.assertTrue(all(a["parent"]!="A5000" for a in actions))
        actions[1]["parent"]="A5000"
        with self.assertRaises(ValueError):policy.compile_plan(rows,actions)

    def test_identity_and_holdout_checks(self):
        (self.old/"test-lock.json").write_text("{}")
        with self.assertRaises(ValueError):retain(self.work,self.old,["existing"])
        (self.old/"test-lock.json").unlink()
        save(self.work/"train-source.json",{})
        with self.assertRaises(ValueError):retain(self.work,self.old,["existing"])
        save(self.work/"train-source.json",dict(split="train",dataset_sha256="xyz"))
        self.source.write_bytes(b'changed')
        with self.assertRaises(ValueError):retain(self.work,self.old,["existing"])


if __name__ == "__main__":
    unittest.main()
