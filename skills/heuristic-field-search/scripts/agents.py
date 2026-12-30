#!/usr/bin/env python3
"""Collect independent text proposals, judge them, then review training diagnostics.

The bridge records advice. It never executes model responses. Use a trusted
text-only CLI in a training-only environment. A fresh cwd is not a sandbox.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import diversity
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROLES = Path(__file__).resolve().parents[1] / "references" / "roles"
DEFAULT_CAPS = [1000, 5000, 10000, 20000, 30000]
HELD_OUT = re.compile(r"(?:^|[^a-z])(?:val(?:idation)?|test|eval(?:uation)?|held.?out)\d*(?:$|[^a-z])", re.I)


def brief(args):
    if args.brief:
        # Custom briefs are authoritative. Do not silently rewrite user prose.
        return args.brief.read_text(encoding="utf8")
    s = (ROLES / "brief.txt").read_text(encoding="utf8")
    s = s.replace("100 calibrated", f"{args.counts[0]} calibrated")
    caps = ",".join(map(str, args.caps))
    s = s.replace(",".join(map(str, DEFAULT_CAPS)), caps)
    if len(args.caps) != 5:
        s = s.replace("Five decimal", "Use these decimal").replace("all five", "all budgets")
    return s


def train_json(path):
    """Require a training declaration and reject obvious split contamination."""
    if (path.suffix != ".json" or HELD_OUT.search(path.resolve().name)
            or any(part.lower() in {"test", "val", "validation", "eval", "heldout"}
                   for part in path.resolve().parts)):
        raise ValueError("Supply a train-only diagnostics JSON file")
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("split") != "train" or len(data) < 2:
        raise ValueError('Include "split": "train" and training measurements')

    def inspect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if HELD_OUT.search(key) or (key.lower() == "split" and item != "train"):
                    raise ValueError(f"Disallowed diagnostics field {key!r}")
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
        elif isinstance(value, str) and HELD_OUT.search(value):
            raise ValueError("Held-out reference in training diagnostics")

    inspect(data)
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def exchange(args, name, text):
    """Re-use a matching completed exchange. A failed or empty call can retry."""
    prompt = args.root / f"{name}.prompt"
    reply = args.root / f"{name}.reply"
    errors = args.root / f"{name}.err"
    if prompt.exists() and prompt.read_text(encoding="utf8") != text:
        raise ValueError(f"Prompt changed for {name}. Use a new --root or --round")
    if reply.exists() and reply.read_text(encoding="utf8").strip():
        if not prompt.is_file():
            raise ValueError(f"Missing original prompt for {name}")
        print(f"Reusing {reply}", flush=True)
        return reply.read_text(encoding="utf8")
    prompt.write_text(text, encoding="utf8")
    cmd = shlex.split(args.command)
    if not cmd:
        raise ValueError("Empty --command")
    stdin = text
    if cmd == ["agy"]:
        if len(text.encode("utf8")) > 120000:
            raise ValueError("Trim diagnostics or proposals to fit the agy argument limit")
        cmd += ["--mode", "plan", "--disable-slash-commands",
                "--print-timeout", f"{args.timeout}s", "-p", text]
        stdin = None
    try:
        with tempfile.TemporaryDirectory() as fresh:
            p = subprocess.run(cmd, cwd=fresh, input=stdin, text=True, encoding="utf8",
                               capture_output=True, timeout=args.timeout + 35)
    except subprocess.TimeoutExpired:
        raise ValueError(f"Agent {name} timed out") from None
    errors.write_text(p.stderr, encoding="utf8")
    if p.returncode or not p.stdout.strip():
        raise ValueError(f"Agent {name} failed or returned no text. Inspect {errors}")
    tmp = reply.with_suffix(".pending")
    tmp.write_text(p.stdout, encoding="utf8")
    tmp.replace(reply)
    print(f"Wrote {reply}", flush=True)
    return p.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("propose", "judge", "review"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--command", default="agy", help="agy or a trusted stdin CLI, e.g. 'python /abs/agent.py'")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--diversify",action="store_true",help="Audit mechanism coverage before judging. Retry one batch on collapse.")
    p.add_argument("--timeout", type=int, default=420, help="agent deadline in seconds")
    p.add_argument("--brief", type=Path, help="verbatim replacement for the default brief")
    p.add_argument("--caps", type=int, nargs="+", default=DEFAULT_CAPS)
    p.add_argument("--counts", type=int, nargs=3, metavar=("TRAIN","VAL","TEST"), default=[100,100,200])
    p.add_argument("--input", type=Path, help="review only, curated training diagnostics JSON")
    p.add_argument("--round", type=int, default=1, help="review round number")
    a = p.parse_args()
    if min(a.caps+a.counts+[a.agents,a.workers,a.timeout,a.round]) < 1 or sorted(set(a.caps)) != a.caps:
        p.error("Use positive counts and ascending distinct caps")
    if (a.stage == "review") != bool(a.input):
        p.error("Only review requires --input")
    a.root.mkdir(parents=True, exist_ok=True)
    try:
        task = brief(a)
        if not task.strip():
            raise ValueError("The brief is empty")

        def request(i):
            return task + f"\nIndependent proposal id {i}."

        ids = range(1, a.agents+1)
        if a.stage == "propose":
            with ThreadPoolExecutor(max_workers=a.workers) as workers:
                list(workers.map(lambda i: exchange(a, str(i), request(i)), ids))
            return
        if a.stage == "judge":
            records = {}
            for i in ids:
                if (a.root / f"{i}.prompt").read_text(encoding="utf8") != request(i):
                    raise ValueError(f"Proposal {i} belongs to a different brief")
                proposal = (a.root / f"{i}.reply").read_text(encoding="utf8").strip()
                if not proposal:
                    raise ValueError(f"Missing reply from agent {i}")
                records[str(i)] = proposal
            if a.diversify:
                report = diversity.audit(a, task, records, exchange)
                # Primary mechanisms get one nomination per family. Preserve
                # smaller-budget alternatives even in a duplicate proposal.
                print("Distinct mechanisms",len(report["representatives"]),"target",report["target"],flush=True)
            material = "Independent proposals\n" + json.dumps(records, ensure_ascii=False)
            if a.diversify:
                material += ("\nGrouped primary mechanisms " + json.dumps(report["rounds"][-1]["groups"])
                    + "\nEach group has one nomination. Repetition is not evidence. "
                    "Also inspect every proposal's fallback at each smaller cap. "
                    "List distinct alternatives by proposal ID and cap, even for duplicate primary "
                    "mechanisms. Nominate a small-budget alternative separately for implementation. "
                    "State clearly when coverage fell short of " + str(report["target"]) + " groups.")
            name = "judge"
        else:
            diagnostics = train_json(a.input)
            previous = "judge" if a.round == 1 else f"review{a.round-1}"
            prior_prompt = (a.root / f"{previous}.prompt").read_text(encoding="utf8")
            if "\nOriginal brief\n" + task + "\n" not in prior_prompt:
                raise ValueError("The previous round used a different brief")
            decision = (a.root / f"{previous}.reply").read_text(encoding="utf8")
            if not decision.strip():
                raise ValueError(f"Empty previous decision from {previous}")
            material = f"Previous decision\n{decision}\nTraining measurements\n{diagnostics}"
            name = f"review{a.round}"
        role = (ROLES / f"{a.stage}.txt").read_text(encoding="utf8")
        exchange(a, name, role + "\nOriginal brief\n" + task + "\n" + material)
    except (OSError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
