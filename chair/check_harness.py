"""Offline contract checks for the bundled surface harness. Uses the standard library."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

CHAIR = Path(__file__).resolve().parent
BUILD = CHAIR.parent / "skills/heuristic-field-search/scripts/harness.py"


def exercise(root):
    subprocess.run([sys.executable, str(BUILD), str(root), "--scene", "chair",
                    "--caps", "5000", "10000", "30000", "--history", "replay"], check=True)
    shutil.copytree(CHAIR / "models", root / "models", dirs_exist_ok=True)
    plan = root / "entrants.json"
    saved = (CHAIR / "entrants.json").read_text()
    plan.write_text(saved)

    def run(*args, error=None):
        r = subprocess.run([sys.executable, "-B", "run.py", *args], cwd=root,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if (error is None and r.returncode != 0) or (error and (not r.returncode or error not in r.stderr)):
            raise RuntimeError(f"Unexpected response from {args}\n{r.stdout}\n{r.stderr}")

    def reject(reason):
        run("freeze", "entrants.json", "--strict", error=reason)
        if list(root.glob("models/*/freeze.json")) or (root / "plan.lock.json").exists():
            raise ValueError("Rejected plan left a lock")

    plan.write_text('{"A5": {}, "A5": {}}')
    reject("Duplicate JSON key")
    partial = json.loads(saved)
    del partial["C30"]
    plan.write_text(json.dumps(partial))
    reject("No independent entry")
    plan.write_text(saved)
    contract = root / "experiment.json"
    original = contract.read_text()
    contract.write_text(original.replace('"chair"', '"lego"'))
    reject("Experiment differs")
    contract.write_text(original)
    field = root / "models/C10/world.py"
    buf = field.read_bytes()
    field.write_bytes(b"# Empty program")
    reject("missing declarations")
    field.write_bytes((root / "models/C5/world.py").read_bytes())
    reject("duplicates")
    field.write_bytes(buf)
    run("check", "entrants.json", "--strict")
    run("freeze", "entrants.json", "--strict")
    run("verify")
    run("test", error="Run lock")
    field.write_bytes(buf + b"\n")
    run("verify", error="ValueError")
    print("Static checks passed, including duplicate, coverage, protocol and tampering cases.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp) / "study")
