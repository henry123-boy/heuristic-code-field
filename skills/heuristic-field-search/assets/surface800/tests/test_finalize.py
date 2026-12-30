"""Offline integration check with fabricated score records. No renderer or field is executed."""
import csv
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HARNESS = Path(__file__).resolve().parents[3] / "scripts" / "harness.py"


def fixture(name, split):
    """Stand in for expensive evaluation in a disposable copy of the engine."""
    import evaluate as e
    if name == "search1" and split == "val" and not (e.ROOT / "retry").exists():
        (e.ROOT / "retry").touch()
        raise RuntimeError("intentional interruption")
    info, _ = e.frozen(name)
    folder = e.ROOT / "results" / name / split
    (folder / "preview").mkdir(parents=True, exist_ok=False)
    ids = list(range(e.COUNT[split]))
    labels = [e.sha(f"{split}-{i}".encode()) for i in ids]
    meta = e.ROOT / "data" / split / f"transforms_{split}.json"
    dataset = e.sha((e.digest(meta) + "".join(labels)).encode())
    manifest = dict(**e.key_for(info, split), ids=ids, preview_only=False, dataset_sha256=dataset,
                    test_lock_sha256=e.test_permission(name) if split == "test" else None,
                    renderer_sha256=e.RENDER_SHA, evaluator_sha256=info["evaluator_sha256"],
                    numpy="fixture", bpy="fixture")
    e.dump(folder / "run.json", manifest)
    rows = []
    for i in ids:
        payload = f"fixture-{name}-{split}-{i}".encode()
        if i in (0, 13):
            (folder / "preview" / f"{i}.png").write_bytes(payload)
        score = 20 + .05 * i + 2 * int(name[-1]) + (3 if (name.startswith("search") == (split == "val")) else 0)
        rows.append(dict(**e.key_for(info, split), view=i, psnr=score, fg=score - 1, blank=0,
                         mse=10**(-score/10), fg_mse=10**((1-score)/10),
                         pred_sha256=e.sha(payload), reference_sha256=labels[i]))
    e.store(folder / "per-view.csv", e.csv_text(e.COLUMNS, rows))
    e.dump(folder / "summary.json", dict(**manifest, **e.stats(rows), queries={"count": 512},
           manifest_sha256=e.digest(folder / "run.json"), scores_sha256=e.digest(folder / "per-view.csv")))


def execute(root, *args, error=None):
    proc = subprocess.run([sys.executable, "-BS", *args], cwd=root, capture_output=True, text=True)
    if (error is None and proc.returncode) or (error and (not proc.returncode or error not in proc.stderr)):
        raise AssertionError(f"{args}\n{proc.stdout}\n{proc.stderr}")


class PublicationTest(unittest.TestCase):
    def test_ladder(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "study"
            caps = [1000, 5000, 10000, 20000, 30000]
            execute(tmp, str(HARNESS), str(d), "--scene", "fixture", "--caps", *map(str, caps),
                    "--counts", "3", "14", "4", "--history", "replay")
            # Only the temporary study's engine gets the stand-in. Freeze its exact bytes.
            engine = d / "evaluate.py"
            source = engine.read_text().split('if __name__ == "__main__":')[0]
            engine.write_text(source + inspect.getsource(fixture) +
                              '\nif __name__ == "__main__": fixture(*sys.argv[1:])\n')
            models = {}
            for family in ("base", "search"):
                for i, cap in enumerate(caps):
                    name = family + str(i)
                    folder = d / "models" / name
                    folder.mkdir()
                    src = "N = []\ndef grid(): pass\ndef pos(v): pass\ndef values(v): pass\n" \
                          "def color(c,d,a): pass\ndef P(x,y,z,a,b): pass\n"
                    (folder / "world.py").write_text(src + "# " + name + (" " * (cap - 300)) + "\n")
                    models[name] = dict(family=family, cap_B=cap, private_note="never export")
            task = d / "champions.json"
            task.write_text(json.dumps(dict(list(models.items())[:-1])))
            execute(d, "finalize.py", "freeze", error="Expected one base")
            task.write_text(json.dumps(models))
            execute(d, "finalize.py", "freeze")
            execute(d, "finalize.py", "freeze")
            execute(d, "finalize.py", "test", error="Run lock")
            for split, count in [("val", 14), ("test", 4)]:
                folder = d / "data" / split
                folder.mkdir(parents=True)
                meta = dict(camera_angle_x=.7, frames=[dict(transform_matrix=[[1.] * 4] * 4)] * count)
                (folder / f"transforms_{split}.json").write_text(json.dumps(meta))
                if split == "val":
                    execute(d, "finalize.py", "val", "--workers", "2", error="exited")
                    self.assertFalse((d / "test-lock.json").exists())
                execute(d, "finalize.py", split, "--workers", "2")
                shutil.rmtree(folder)
                execute(d, "finalize.py", split)
            out = d / "bundle"
            execute(out, "verify.py")
            self.assertFalse(any(b"never export" in p.read_bytes() for p in out.rglob("*") if p.is_file()))
            with (out / "frontier.csv").open() as f:
                pooled = [r for r in csv.DictReader(f) if r["family"] == "*"]
            self.assertEqual([r["model"] for r in pooled], [f"search{i}" for i in range(5)])
            for path, msg in [("models/search1/world.py", "Incorrect size"), ("previews/base4.png", "Preview changed"),
                              ("camera.json", "Camera changed"), ("results.csv", "Summary differs"),
                              ("frontier.csv", "Frontier disagrees")]:
                p = out / path
                original = p.read_bytes()
                p.write_bytes(original + b"changed")
                execute(out, "verify.py", error=msg)
                p.write_bytes(original)
            p = out / "per-view.csv"
            p.write_text(p.read_text().replace(",20.0,", ",19.0,", 1))
            execute(out, "verify.py", error="Bad psnr")


if __name__ == "__main__":
    unittest.main()
