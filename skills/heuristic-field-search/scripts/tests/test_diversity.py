import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diversity import audit, partition


class CoverageTest(unittest.TestCase):
    def test_partition_is_total_and_disjoint(self):
        for groups in ([[1, 1], [2]], [[1]], [[1], [2], []], [[1, True]], [[1], [3]]):
            with self.assertRaises(ValueError):
                partition(json.dumps(dict(groups=groups)), [1, 2])
        self.assertEqual(partition('{"groups":[[2,1]]}', [1, 2]), [[2, 1]])

    def run_case(self, first, second=None):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = SimpleNamespace(root=root, workers=2)
            def exchange(args, name, text):
                if name.startswith("group"):
                    return json.dumps({"groups":first if name=="group0" else second})
                self.assertNotIn("PRIVATE_OLD_REPRESENTATION", text)
                return "candidate " + name
            records = {str(i): "PRIVATE_OLD_REPRESENTATION" for i in range(1,5)}
            report = audit(args, "common blind brief", records, exchange)
            self.assertEqual(report, json.loads((root / "coverage.json").read_text()))
            return report, records

    def test_sufficient_diversity_keeps_single_batch(self):
        report, answers = self.run_case([[2,1], [3], [4]])
        self.assertTrue(report["met"])
        self.assertEqual(report["representatives"], [2,3,4])
        self.assertEqual(len(answers), 4)

    def test_collapse_retry_is_bounded(self):
        report, answers = self.run_case([[1,2,3,4]], [[1,2,3,4,5,6,7,8]])
        self.assertFalse(report["met"])
        self.assertEqual(len(answers), 8)
        self.assertEqual(len(report["rounds"]), 2)

    def test_rescue_nominates_one_representative_per_group(self):
        report, _ = self.run_case([[1,2,3,4]], [[3,1,2,4],[5,6],[8,7]])
        self.assertEqual(report["representatives"], [3,5,8])


if __name__ == "__main__":
    unittest.main()
