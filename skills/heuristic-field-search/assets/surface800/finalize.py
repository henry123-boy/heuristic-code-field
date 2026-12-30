"""Freeze a paired study, score each staged split and export a portable release.

    python finalize.py freeze             # champions.json and models/NAME/world.py
    python finalize.py val --workers 2    # after staging only data/val
    python finalize.py test --workers 2   # after lock, stage data/test
    python finalize.py bundle             # optional, rebuild from completed records

Rerun the interrupted phase to resume. Only execute trusted, reviewed programs.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import compare
import evaluate as ev
from evaluate import ROOT, check, digest, dump, read, store
import run
import verify

ENTRANTS = ROOT / "entrants.json"
BUNDLE = ROOT / "bundle"


def remember(path, value):
    if path.exists():
        check(read(path) == value, f"Existing {path.name} differs from this study")
    else:
        dump(path, value, new=True)


def check_slots(entries):
    caps = read(run.CONTRACT)["caps"]
    slots = {(spec["family"], spec["cap_B"]) for spec in entries.values()}
    check(len(entries) == len(slots) and slots == {(f, c) for f in ("base", "search") for c in caps},
          "Expected one base and one search program at every cap")
    check(len({k.casefold() for k in entries}) == len(entries), "Model names must also differ ignoring case")


def registered():
    models = run.frozen()
    check_slots(models)
    check(read(run.PLAN)["strict"], "Require strict plan")
    check(read(ENTRANTS) == {k: dict(family=v["family"], cap_B=v["cap_B"]) for k, v in models.items()},
          "Entrants changed after freezing")
    return models


def freeze():
    champions = read(ROOT / "champions.json")
    check_slots(champions)
    entrants = {}
    for name, champion in champions.items():
        field = ev.directory(name) / "world.py"
        check(field.is_file(), f"Missing {field}")
        if "sha256" in champion:
            check(champion["sha256"] == digest(field), f"Changed champion {name}")
        if "bytes" in champion:
            check(champion["bytes"] == field.stat().st_size, f"Size changed for {name}")
        # Keep optional proposal and training metadata outside the public lock.
        entrants[name] = dict(family=champion["family"], cap_B=champion["cap_B"])
    if not run.PLAN.exists():
        run.withheld("val")
        run.withheld("test")
        run.inspect_plan(ROOT / "champions.json", strict=True)
        remember(ENTRANTS, entrants)
        run.freeze(ENTRANTS, strict=True)
    check(read(ENTRANTS) == entrants, "Champion list differs from existing plan")
    print("FROZEN PLAN", len(registered()), digest(run.PLAN), flush=True)


def record_split(split):
    path = ROOT / "data" / split / f"transforms_{split}.json"
    meta = read(path)
    check(len(meta["frames"]) == ev.COUNT[split], f"Wrong {split} view count")
    remember(ROOT / f"{split}-metadata.json", dict(transforms_sha256=digest(path)))
    if split == "val":
        i = 13 if ev.COUNT["val"] > 13 else 0
        matrix = meta["frames"][i]["transform_matrix"]
        remember(ROOT / "preview-camera.json", dict(camera_angle_x=meta["camera_angle_x"], source_view=i,
                 pose=matrix[:3], frames=[dict(transform_matrix=matrix)]))


def evaluate_all(models, split, workers):
    """Use a fresh Blender interpreter per field. Resume only missing frames."""
    pending = []
    for name in models:
        if (ROOT / "results" / name / split / "summary.json").exists():
            compare.completed(name, split)
            print("ALREADY COMPLETE", name, split, flush=True)
        else:
            pending.append(name)
    if not pending:
        return
    record_split(split)
    pending.sort(key=lambda name: (models[name]["cap_B"], name))
    workers = min(workers, len(pending))
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    active = {}
    try:
        while pending or active:
            for slot in range(workers):
                if slot not in active and pending:
                    name = pending.pop()
                    log = logs / f"{split}-{name}.log"
                    cmd = [sys.executable, "-Bu", str(ROOT / "evaluate.py"), name, split]
                    if workers > 1 and len(cpus) >= workers and shutil.which("taskset"):
                        cmd = ["taskset", "-c", ",".join(map(str, cpus[slot::workers])), *cmd]
                    print("START", name, split, log, flush=True)
                    with log.open("ab") as f:
                        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
                    active[slot] = proc, name, log
            time.sleep(.5)
            for slot, (proc, name, log) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                del active[slot]
                check(code == 0, f"{name} {split} exited {code}. See {log} and rerun this phase to resume")
                info, _ = compare.completed(name, split)
                print("COMPLETE", name, split, info["n"], info["psnr"], info["fg"], flush=True)
    finally:
        for proc, _, _ in active.values():
            if proc.poll() is None:
                proc.terminate()
        for proc, _, _ in active.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def evidence_for(split, runs):
    meta = read(ROOT / f"{split}-metadata.json")
    info, scores = next(iter(runs.values()))
    raw = meta["transforms_sha256"] + "".join(scores[i]["reference_sha256"] for i in range(ev.COUNT[split]))
    check(ev.sha(raw.encode()) == info["dataset_sha256"], f"Changed {split} dataset")
    return dict(**meta, dataset_sha256=info["dataset_sha256"], numpy=info["numpy"], bpy=info["bpy"],
                scores_sha256={name: r["scores_sha256"] for name, (r, _) in runs.items()})


def write_readme(folder, table):
    cfg = read(folder / "experiment.json")
    idx = read(folder / "camera.json")["source_view"]
    counts = cfg["counts"]
    pooled = [r for r in verify.rows(folder / "frontier.csv") if r["family"] == "*"]
    example = pooled[0]["model"]
    lines = [
        f'# {cfg["scene"]} · executable surface fields', "",
        f'{counts["train"]} training, {counts["val"]} validation and {counts["test"]} test views. '
        f'Benchmark history is marked `{cfg["history"]}`.', "",
        "## Reproduce a preview", "",
        "Use Python 3.11 in this folder. The first command checks the saved numbers and hashes "
        "with the standard library alone. The preview requires Blender's Python package and NumPy.", "",
        "```sh", "python verify.py", "python -m pip install -r requirements.txt",
        f"OPENBLAS_NUM_THREADS=1 python replay.py models/{example}/world.py camera.json 0 --out render",
        "```", "", f"The bundled camera at index 0 is validation view {idx}. Open `render/0.png`. "
        "Use only trusted field programs. The renderer executes Python code.", "",
        "## Paired programs", "",
        "Each cell shows actual bytes and mean test PSNR in dB. Click a name for its program. "
        "Wins count paired views where search improved on base at the same cap.", "",
        "| Cap (B) | Base | Search | Δ test (dB) | Wins |",
        "|---:|---:|---:|---:|---:|",
    ]
    def cell(r):
        name = r["model"]
        return f'[{name}](models/{name}/world.py) · {int(r["bytes"]):,} B · {float(r["test_psnr"]):.3f}'
    for base, search in zip(table[::2], table[1::2]):
        lines.append(f'| {int(base["cap_B"]):,} | {cell(base)} | {cell(search)} | '
                     f'{float(search["test_delta_vs_base"]):+.3f} | {search["test_wins_vs_base"]} |')
    lines += ["", "## Validation-selected frontier", "",
              "Each budget can reuse a smaller field. The highest mean validation PSNR wins, "
              "with ties broken by fewer bytes and then by name.", "",
              "| Cap (B) | Program | Actual B | Val dB | Test dB | Preview |",
              "|---:|---|---:|---:|---:|---|"]
    for r in pooled:
        name = r["model"]
        lines.append(f'| {int(r["cap_B"]):,} | [{name}](models/{name}/world.py) | {int(r["bytes"]):,} | '
                     f'{float(r["val_psnr"]):.3f} | {float(r["test_psnr"]):.3f} | [Image](previews/{name}.png) |')
    lines += ["", "The complete NumPy field including decoder and learned state counts toward the cap. "
              "The renderer, libraries, offline fitting code and camera are external. RGB scores use "
              "800 × 800 white-background Raw PNGs from Cycles with 8 samples. Compute PSNR for each view "
              "with peak 1, then average dB. Foreground uses reference alpha above 0.5. "
              "The lower decile uses the nearest rank.", "",
              "[All scores](results.csv) · [Per-view records](per-view.csv) · [All frontiers](frontier.csv) · "
              "[Predicted previews](previews/)", "",
              "Verification checks the recorded MSE, hashes and selection. Independent pixel verification "
              "requires the original dataset. Correlated views of one scene cannot establish general performance.", ""]
    store(folder / "README.md", "\n".join(lines))


def export(models):
    """Copy a small allowlist. Exclude raw inputs, credentials, arbitrary logs and proposal text."""
    run.report(models, include_test=True)
    if BUNDLE.exists():
        check(digest(BUNDLE / "plan.lock.json") == digest(run.PLAN) and
              digest(BUNDLE / "test-lock.json") == digest(run.LOCK), "Bundle belongs to another lock")
        for split in ("val", "test"):
            check(read(BUNDLE / "evidence.json")[split] == evidence_for(split, run.collect(split, models)),
                  f"Existing {split} bundle differs from the study")
        verify.verify(BUNDLE)
        return
    with tempfile.TemporaryDirectory(prefix=".release-", dir=ROOT) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        for fn in ("renderer.py", "replay.py", "verify.py", "experiment.json", "plan.lock.json", "entrants.json",
                   "validation-choice.json", "test-lock.json", "frontier.csv"):
            shutil.copyfile(ROOT / fn, folder / fn)
        shutil.copyfile(ROOT / "preview-camera.json", folder / "camera.json")
        ev.store(folder / "requirements.txt", "numpy==1.26.4\nbpy==4.3.0\n")
        idx = read(folder / "camera.json")["source_view"]
        (folder / "previews").mkdir()
        for name in models:
            dst = folder / "models" / name
            dst.mkdir(parents=True)
            for fn in ("world.py", "freeze.json"):
                shutil.copyfile(ev.directory(name) / fn, dst / fn)
            preview = ROOT / "results" / name / "val" / "preview" / f"{idx}.png"
            shutil.copyfile(preview, folder / "previews" / f"{name}.png")
        evidence = dict(camera_sha256=digest(folder / "camera.json"), replay_sha256=digest(folder / "replay.py"),
                        test_lock_sha256=digest(run.LOCK))
        records = []
        for split in ("val", "test"):
            runs = run.collect(split, models)
            evidence[split] = evidence_for(split, runs)
            for _, scores in runs.values():
                records.extend({k: row[k] for k in verify.MEASUREMENTS} for row in scores.values())
        dump(folder / "evidence.json", evidence)
        store(folder / "per-view.csv", ev.csv_text(verify.MEASUREMENTS, records))
        table = verify.summarize(folder)
        store(folder / "results.csv", ev.csv_text(list(table[0]), table))
        write_readme(folder, table)
        subprocess.run([sys.executable, "-BS", "verify.py"], cwd=folder, check=True)
        folder.rename(BUNDLE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "val", "test", "bundle"))
    p.add_argument("--workers", type=int, default=1, help="Concurrent fields. Reduce if RAM is limited.")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.phase == "freeze":
        freeze()
    else:
        models = registered()
        if args.phase == "val":
            if not run.LOCK.exists():
                run.withheld("test")
                evaluate_all(models, "val", args.workers)
                evidence_for("val", run.collect("val", models))
                run.report(models, include_test=False)
                run.lock(models)
            run.verify_lock(models)
        else:
            run.verify_lock(models)
            if args.phase == "test":
                evaluate_all(models, "test", args.workers)
            export(models)
            print("BUNDLE", BUNDLE)
    print("DONE", args.phase, flush=True)


if __name__ == "__main__":
    main()
