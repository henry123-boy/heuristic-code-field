"""Offline regression tests. No scene, model, GPU, network or agent account needed."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent / "assets/search")]
import agents
import plan
import policy
import search


class PolicyTests(unittest.TestCase):
    def test_trials_and_budget_local_refits(self):
        caps = [1000, 4999, 5000, 10000, 20000, 30000]
        controls, pilots, extra = plan.controls(caps), plan.pilots(caps), plan.extensions(caps)
        trials = controls | pilots | extra
        self.assertEqual(len(trials), sum(map(len, [controls, pilots, extra])))
        for cap in caps:
            pool = [t for t in trials.values() if t["cap_B"] == cap]
            self.assertEqual(sum(t["family"] == "base" for t in pool), 1)
            expected = {"fourier", "siren"}
            if cap >= 5000:
                expected.update(["wave", "reflect"])
            self.assertEqual({t["algorithm"] for t in pool if t["family"] == "search"}, expected)
        rows = [dict(**spec, name=name, bytes=800, psnr=21 if name in controls else 20,
                     contour_mse=.03 if spec["cap_B"] == 1000 else .01, interior_mse=.01)
                for name, spec in trials.items()]
        refits = policy.compile_plan(rows, policy.propose(rows))
        self.assertEqual([x["cap_B"] for x in refits.values()], caps)
        for refit in refits.values():
            self.assertEqual(refit["family"], "search")
            self.assertEqual(controls[refit["parent"]]["cap_B"], refit["cap_B"])
        self.assertGreater(refits["R1000"]["mask_weight"], refits["R5000"]["mask_weight"])

    def test_only_bounded_actions(self):
        rows = [dict(name=k, **spec) for k, spec in plan.controls([1000, 5000]).items()]
        a = dict(parent="B1000", variant=1, lr_scale=.45, mask_weight=.03, steps_scale=1)
        b = dict(parent="B5000", variant=2, lr_scale=1.6, mask_weight=.4, steps_scale=2.5)
        payload = json.dumps({"actions": [a, b]})
        self.assertEqual(policy.parse("Decision\n```json\n" + payload + "\n```"), [a, b])
        self.assertEqual(policy.compile_plan(rows, policy.parse(payload))["R5000"]["steps"],
                         [6000, 15000, 3500])
        invalid = [dict(parent="unknown"), dict(parent=[]), dict(variant=2), dict(variant=False), dict(execute="ignored"),
                   dict(mask_weight=.401), dict(lr_scale=True), dict(lr_scale=float("nan")),
                   dict(steps_scale=.99), dict(steps_scale=float("inf"))]
        for actions in ([a], [a, a], [a, b, b], [{}, b], *([dict(a, **bad), b] for bad in invalid)):
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                policy.compile_plan(rows, actions)
        for bad in ('{"actions":[], "code":0}', '{"actions":1}', 'not json', 'null',
                    '{"actions":[null]}', '{"actions":[],"actions":[]}',
                    '{"actions":[{"variant":0,"variant":1}]}', f"```json\n{payload}\n```\n```json\n{payload}\n```"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy.parse(bad)

    def test_collection_rejects_misaligned_training_records(self):
        for change in (dict(split="test"), dict(ids=[1]), dict(dataset_sha256="other")):
            baseline = dict(split="train", ids=[0], dataset_sha256="abc", rows=[])
            records = [{}, {}, {}, baseline, dict(baseline, **change), baseline]
            with patch.object(policy, "read", side_effect=records), self.assertRaisesRegex(ValueError, "aligned"):
                policy.collect()

    def test_text_bridge_isolated_and_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = folder / "agents"
            train = folder / "train.json"
            agent = folder / "stdin fixture.py"
            agent.write_text("from pathlib import Path\nimport sys\n"
                             "assert sys.stdin.read().strip() and not list(Path.cwd().iterdir())\n"
                             "print(Path.cwd())\n")
            cmd = [sys.executable, "-BS", str(SCRIPTS / "agents.py")]
            flags = ["--root", str(log), "--agents", "2", "--caps", "1000", "5000",
                     "--command", shlex.join([sys.executable, "-BS", str(agent)])]
            train.write_text('{"split":"train","rows":[{"psnr":19}]}')
            for iteration in range(2):
                for phase in ("propose", "judge", "review"):
                    args = ["--input", str(train)] if phase == "review" else []
                    subprocess.run([*cmd, phase, *flags, *args], check=True, capture_output=True)
                if not iteration:
                    agent.unlink()  # a resume must not launch the command again
            replies = {p.read_text().strip() for p in log.glob("*.reply")}
            self.assertEqual(len(replies), 4)
            self.assertTrue(all(not Path(path).exists() for path in replies))
            self.assertNotIn("Previous decision", (log / "1.prompt").read_text())
            for bad in ({"split": "val"}, {"test_psnr": 20}, {"path": "data/test/r_0.png"}):
                train.write_text(json.dumps(dict(split="train", rows=[bad])))
                with self.assertRaises(ValueError):
                    agents.train_json(train)


class ResumeTests(unittest.TestCase):
    """Exercise the actual phase controller with staging and every subprocess mocked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        self.root.mkdir()
        search.record(self.root / "experiment.json", dict(scene="example", history="fresh",
                      caps=search.DEFAULT, counts=dict(train=100, val=100, test=200)))

    def invoke(self, until, fail=None):
        seen = []
        def stage(work, source, split):
            seen.append(split)
            return {"split": split, "dataset_sha256": "fixture"}

        def launch(command, **kwargs):
            name, action = command[2], command[3] if len(command) > 3 else None
            if (name, action) == fail:
                raise RuntimeError("interrupted")
            if name == "finalize.py" and action == "freeze":
                (self.root / "plan.lock.json").write_text("{}")
            if name == "finalize.py" and action == "val":
                (self.root / "test-lock.json").write_text("{}")
            if name == "run.py":
                self.assertEqual(action, "verify")
            else:
                self.assertIn(name, ["finalize.py", "bundle/verify.py"])
            return SimpleNamespace(wait=lambda timeout: 0)

        argv = ["search.py", str(self.root), "--data", str(self.root.parent / "source"),
                "--scene", "example", "--history", "fresh", "--until", until]
        with (patch.object(sys, "argv", argv), patch.object(search, "stage", stage),
              patch.object(subprocess, "Popen", side_effect=launch), redirect_stdout(io.StringIO())):
            search.main()
        return seen

    def test_interrupted_freeze_no_further_training(self):
        (self.root / "entrants.json").write_text("{}")
        self.assertEqual(self.invoke("freeze"), [])
        self.assertTrue((self.root / "plan.lock.json").exists())
        self.assertEqual(self.invoke("freeze"), [])

    def test_agent_error_requires_explicit_fallback(self):
        argv=["search.py",str(self.root),"--data",str(self.root.parent/"src"),
              "--scene","example","--history","fresh","--until","init",
              "--agent-command","fixture"]
        with (patch.object(sys,"argv",argv), patch.object(search,"stage",return_value={}),
              patch.object(subprocess,"Popen",return_value=SimpleNamespace(wait=lambda timeout:1)) as launch,
              redirect_stdout(io.StringIO())):
            with self.assertRaises(RuntimeError):search.main()
            self.assertFalse((self.root/"agent-fallback.json").exists())
            argv.append("--allow-internal-fallback")
            search.main()
            search.main()
            self.assertEqual(launch.call_count,2)
            self.assertEqual(search.read(self.root/"agent-fallback.json")["task"],"propose")

    def test_no_early_holdout_or_clock_reset(self):
        self.assertEqual(self.invoke("init"), ["train"])
        clock = (self.root / "started.json").read_bytes()
        self.assertEqual(self.invoke("init"), ["train"])
        self.assertEqual((self.root / "started.json").read_bytes(), clock)
        (self.root / "plan.lock.json").write_text("{}")
        self.assertEqual(self.invoke("freeze"), [])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.invoke("test", ("finalize.py", "val"))
        self.assertEqual(self.invoke("val"), ["val"])
        self.assertEqual(self.invoke("val"), [])
        self.assertEqual(self.invoke("test"), ["test"])
        self.assertEqual(self.invoke("test"), ["test"])


if __name__ == "__main__":
    unittest.main()
