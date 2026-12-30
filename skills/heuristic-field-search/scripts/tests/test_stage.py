"""Standard-library tests. All inputs are synthetic byte fixtures."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from stage import sha, stage


def example_png(value, channels=6):
    def chunk(tag, blob):
        return (struct.pack(">I", len(blob)) + tag + blob
                + struct.pack(">I", zlib.crc32(tag + blob)))
    header = struct.pack(">IIBBBBB", 800, 800, 8, channels, 0, 0, 0)
    rows = (bytes([0]) + bytes([value])*3200) * 800
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)/"study"
        self.work.mkdir()
        self.data = self.work/"data"
        self.src = Path(tmp.name)/"raw"
        self.bundles = Path(tmp.name)/"bundles"
        self.bundles.mkdir()
        self.contract = self.work/"experiment.json"
        self.contract.write_text(json.dumps({"history": "fresh",
                                            "counts": {"train":2,"val":1,"test":1}}))
        for split, ids in (("train", [1,2]), ("val",[3]), ("test",[4])):
            (self.src/split).mkdir(parents=True)
            frames = []
            for i, value in enumerate(ids):
                frames.append(dict(file_path=f"./{split}/r_{i}",
                                   transform_matrix=[[1,0,0,value],[0,1,0,0],[0,0,1,0],[0,0,0,1]]))
                (self.src/split/f"r_{i}.png").write_bytes(example_png(value))
            (self.src/f"transforms_{split}.json").write_text(json.dumps(
                dict(frames=frames,camera_angle_x=.62)))
            with zipfile.ZipFile(self.bundles/f"{split}.zip","w") as archive:
                for p in [self.src/f"transforms_{split}.json",*(self.src/split).glob("*.png")]:
                    archive.write(p,p.relative_to(self.src))

    def plan(self):
        (self.work/"plan.lock.json").write_text(json.dumps(
            dict(contract=sha(self.contract.read_bytes()),models={"m":{}})))

    def lock(self, val):
        (self.work/"test-lock.json").write_text(json.dumps(
            dict(val_dataset_sha256=val["dataset_sha256"],models={"m":{}})))

    def test_full_cli_and_resume(self):
        (self.src/"train"/"r_0_depth.png").write_bytes(b"unused")
        # An invalid held-out archive must have no effect on train.
        (self.src/"val.zip").write_bytes(b"invalid")
        output = subprocess.check_output(
            [sys.executable,"-B",str(SCRIPTS/"stage.py"),self.work,self.src,"train"])
        result = json.loads(output)
        self.assertEqual(result,stage(self.work,self.bundles,"train"))
        self.assertEqual(list(self.data.iterdir()),[self.data/"train"])
        self.assertEqual(len(list((self.data/"train/train").iterdir())),2)
        self.plan()
        val = stage(self.work,self.bundles,"val")
        self.lock(val)
        test = stage(self.work,self.src,"test")
        self.assertEqual(test,stage(self.work,self.bundles,"test"))
        self.assertEqual(test["dataset_sha256"],sha((
            sha((self.src/"transforms_test.json").read_bytes()) +
            sha((self.src/"test/r_0.png").read_bytes())).encode()))

    def test_authorization_before_input(self):
        with self.assertRaisesRegex(ValueError,"freeze"):
            stage(self.work,self.src/"missing","val")
        self.plan()
        with self.assertRaisesRegex(ValueError,"test-lock"):
            stage(self.work,self.src/"missing","test")
        self.contract.write_text(self.contract.read_text()+" ")
        with self.assertRaisesRegex(ValueError,"Invalid plan"):
            stage(self.work,self.src,"val")
        self.assertFalse(self.data.exists())

    def test_changed_resume(self):
        stage(self.work,self.src,"train")
        p = self.src/"train/r_0.png"
        original = p.read_bytes()
        p.write_bytes(example_png(8))
        with self.assertRaisesRegex(ValueError,"already staged"):
            stage(self.work,self.src,"train")
        self.assertEqual((self.data/"train/train/r_0.png").read_bytes(),original)
        self.assertEqual(list(self.data.iterdir()),[self.data/"train"])

    def test_cross_split_identity(self):
        stage(self.work,self.src,"train")
        self.plan()
        (self.src/"val/r_0.png").write_bytes(example_png(1))
        with self.assertRaisesRegex(ValueError,"Duplicate PNG"):
            stage(self.work,self.src,"val")
        val = stage(self.work,self.bundles,"val")
        self.lock(val)
        path = self.src/"transforms_test.json"
        metadata = json.loads(path.read_bytes())
        metadata["frames"][0]["transform_matrix"][0][3] = 3.00000001
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError,"Duplicate pose"):
            stage(self.work,self.src,"test")
        (self.data/"val/val/r_0.png").write_bytes(example_png(8))
        with self.assertRaisesRegex(ValueError,"differs from test lock"):
            stage(self.work,self.bundles,"test")
        self.assertFalse((self.data/"test").exists())

    def test_bad_frame_metadata(self):
        tf = self.src/"transforms_train.json"
        original = tf.read_bytes()
        for key,value in (("file_path","../../outside"),("file_path","/tmp/outside"),
                          ("transform_matrix",[[0]*4]*4)):
            obj = json.loads(original)
            obj["frames"][1][key] = value
            tf.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                stage(self.work,self.src,"train")
            self.assertEqual(list(self.data.iterdir()),[])

    def test_invalid_png_or_duplicate(self):
        for invalid in (b"\x89PNG\r\n\x1a\n", example_png(1), example_png(2,2), example_png(2)[:-4]):
            (self.src/"train/r_1.png").write_bytes(invalid)
            with self.assertRaises(ValueError):
                stage(self.work,self.src,"train")
            self.assertEqual(list(self.data.iterdir()),[])

    def test_zip_traversal(self):
        with zipfile.ZipFile(self.bundles/"train.zip","a") as archive:
            archive.writestr("../escape.txt",b"no")
        with self.assertRaisesRegex(ValueError,"Unsafe"):
            stage(self.work,self.bundles,"train")
        self.assertEqual(list(self.data.iterdir()),[])

    def test_symlinks(self):
        self.data.symlink_to(self.src,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,"Symlink"):
            stage(self.work,self.src,"train")
        self.data.unlink()
        stage(self.work,self.src,"train")
        self.plan()
        p = self.data/"train/train/r_1.png"
        p.unlink()
        p.symlink_to(self.src/"train/r_1.png")
        with self.assertRaisesRegex(ValueError,"regular file"):
            stage(self.work,self.src,"val")
        self.assertFalse((self.data/"val").exists())


if __name__ == "__main__":
    unittest.main()
