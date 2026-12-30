#!/usr/bin/env python3
"""Render paired training probes and optionally choose candidates before freeze.

Run in a generated study with only the training split staged. Never execute
unreviewed fields. Every program runs in a separate interpreter.
"""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run
import evaluate as ev
from evaluate import check, digest, dump, read

CHAMPIONS = ROOT / "champions.json"


def training_only():
    run.withheld("val")
    run.withheld("test")
    for lock in (run.PLAN, run.CHOSEN, ev.LOCK, ROOT / "entrants.json"):
        check(not lock.exists(), f"Selection closed by {lock.name}")
    check(not any((ROOT / "models").glob("*/freeze.json")), "A field is already frozen")
    cfg = read(run.CONTRACT)
    check(cfg["counts"] == ev.COUNT and cfg["renderer_sha256"] == ev.RENDER_SHA == digest(ev.RENDERER)
          and ev.PROTOCOL == cfg["scene"] + "-800-cycles8-white-raw-png-meanPSNR-field-" + ev.RENDER_SHA[:12],
          "Experiment does not match the evaluator")
    return cfg["caps"]


def regions(files, directory, rows):
    """Mean within-view RGB MSE on a 7 px silhouette band and foreground interior."""
    import numpy as np
    from PIL import Image, ImageFilter

    metrics = {"contour_mse": [], "interior_mse": []}
    for i, row in rows.items():
        png = directory / "preview" / f"{i}.png"
        check(digest(png) == row["pred_sha256"], f"Preview changed at {i}")
        check(digest(files[i]) == row["reference_sha256"], f"Training reference changed at {i}")
        with Image.open(files[i]) as im:
            a = im.getchannel("A")
            edge = ((np.asarray(a.filter(ImageFilter.MaxFilter(7))) > 127) &
                    (np.asarray(a.filter(ImageFilter.MinFilter(7))) <= 127))
            inside = (np.asarray(a) > 127) & ~edge
            rgba = np.asarray(im, dtype=np.float32) / 255
        target = 1 + (rgba[..., :3] - 1) * rgba[..., 3:]
        with Image.open(png) as pred:
            error = ((np.asarray(pred.convert("RGB"), dtype=np.float32) / 255 - target)**2).mean(axis=2)
        for key, mask in (("contour_mse", edge), ("interior_mse", inside)):
            if mask.any():
                metrics[key].append(float(error[mask].mean()))
    return {key: sum(vals) / len(vals) if vals else None for key, vals in metrics.items()}


def collect(info, spec, ids, dataset):
    name = info["model"]
    check(ev.world_info(name)[0] == info, "Field changed during preview")
    folder = ROOT / "results" / name / ("preview-train-" + "-".join(map(str, ids)) + "-" + info["sha256"][:12])
    runfile, scores = folder / "run.json", folder / "per-view.csv"
    manifest, summary = read(runfile), read(folder / "summary.json")
    _, _, files, hashes, train_sha = dataset
    check(manifest["ids"] == ids and manifest["preview_only"] is True and manifest["split"] == "train"
          and manifest["dataset_sha256"] == train_sha and manifest["test_lock_sha256"] is None
          and all(manifest[k] == v for k, v in info.items())
          and all(summary[k] == v for k, v in manifest.items())
          and digest(runfile) == summary["manifest_sha256"] and digest(scores) == summary["scores_sha256"],
          "Mismatch in training preview, data, renderer or model")
    key = ev.key_for({**info, "recipe": name, "cap_B": info["bytes"]}, "train")
    rows = ev.scores_csv(scores, key, ids, hashes)
    check(set(rows) == set(ids) and all(int(r["blank"]) == 0 for r in rows.values()), "Missing or blank frame")
    stats = ev.stats(list(rows.values()))
    check(all(summary[k] == v for k, v in stats.items()), "Training summary mismatch")
    return dict(name=name, family=spec["family"], cap_B=spec["cap_B"], bytes=info["bytes"], sha256=info["sha256"],
                psnr=stats["psnr"], fg=stats["fg"], p10=stats["p10"], **regions(files, folder, rows))


def choose(rows, caps):
    """Match declared caps, excluding copies of the controls and repeat files."""
    selected = {}
    seen = set()
    for family in ("base", "search"):
        for cap in caps:
            pool = [r for r in rows if r["cap_B"] == cap and r["family"] == family]
            if family == "base":
                check(len(pool) == 1, f"Expected one successful base at {cap} B, got {len(pool)}")
            pool = [r for r in pool if r["sha256"] not in seen]
            check(pool, f"Missing distinct successful {family} at {cap} B")
            winner = min(pool, key=lambda r: (-r["psnr"], r["bytes"], r["name"]))
            name = winner["name"]
            check(digest(ev.directory(name) / "world.py") == winner["sha256"], f"{name} changed after scoring")
            selected[name] = {k: winner[k] for k in ("family", "cap_B", "bytes", "sha256")}
            seen.add(winner["sha256"])
    return selected


def schedule(args, ids):
    caps = training_only()
    plan = read(args.plan)
    check(isinstance(plan, dict) and plan, "Need trial names with family and cap_B")
    check(len({s.casefold() for s in plan}) == len(plan), "Trial names must differ ignoring case")
    check(args.output.resolve() not in {args.plan.resolve(), CHAMPIONS, run.CONTRACT}, "Invalid output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.select and CHAMPIONS.exists():
        # A failed selection must not leave a stale input for finalize.py.
        CHAMPIONS.replace(ROOT / "champions.previous.json")
    state = dict(split="train", ids=ids, rows=[], errors=[])
    todo, active = [], {}
    folder = ROOT / "logs"
    folder.mkdir(exist_ok=True)
    original = run.engine(), digest(args.plan), digest(run.CONTRACT)

    def fail(name, reason):
        print("FAILED", name, reason, flush=True)
        state["errors"].append(dict(name=name, error=str(reason)))
        dump(args.output, state)

    for name, spec in plan.items():
        try:
            run.validate_entry(name, spec)
            check(spec["family"] in ("base", "search"), "Expected base or search")
            info = ev.world_info(name)[0]
            for k in ("bytes", "sha256"):
                check(k not in spec or spec[k] == info[k], f"Stale trial {k}")
            todo.append(info)
        except (OSError, SyntaxError, ValueError, TypeError, KeyError) as exc:
            fail(name, exc)
    check(todo, "All trials failed preflight")
    dataset = ev.dataset("train")
    state["dataset_sha256"] = dataset[-1]
    dump(args.output, state)
    pending=[]
    for info in todo:
        name=info["model"]
        cached=ROOT / "results" / name / ("preview-train-"+"-".join(map(str,ids))+"-"+info['sha256'][:12])
        if (cached/"summary.json").is_file():
            row=collect(info,plan[name],ids,dataset)
            state["rows"].append(row)
            print("CACHED",name,row["bytes"],row["psnr"],flush=True)
        else:
            pending.append(info)
    todo=sorted(pending,key=lambda r:(r["bytes"],r["model"]))
    workers = min(args.workers, len(todo))
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        while todo or active:
            for slot in range(workers):
                if slot in active or not todo:
                    continue
                training_only()
                info = todo.pop()
                name = info["model"]
                log = folder / f'train-{name}-{info["sha256"][:12]}.log'
                cmd = [sys.executable, "-Bu", "run.py", "preview", name, "--ids", ",".join(map(str, ids))]
                if workers > 1 and len(cpus) >= workers and shutil.which("taskset"):
                    cmd = ["taskset", "-c", ",".join(map(str, cpus[slot::workers])), *cmd]
                print("START", name, log.name, flush=True)
                with log.open("ab") as f:
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                active[slot] = proc, info, log
            time.sleep(.3)
            for slot, (proc, info, log) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                del active[slot]
                name = info["model"]
                try:
                    check(code == 0, f"Preview exited {code}, see logs/{log.name}")
                    row = collect(info, plan[name], ids, dataset)
                except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                    fail(name, exc)
                    continue
                state["rows"].append(row)
                print("SCORED", name, row["bytes"], row["psnr"], flush=True)
                dump(args.output, state)
    finally:
        for proc, _, _ in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                proc.wait()
    state["rows"].sort(key=lambda r: (r["cap_B"], r["family"], -r["psnr"], r["name"]))
    state["errors"].sort(key=lambda r: r["name"])
    dump(args.output, state)
    check(state["rows"], "All training previews failed")
    check(training_only() == caps and original == (run.engine(), digest(args.plan), digest(run.CONTRACT)),
          "Engine, plan or protocol changed during scoring")
    check(ev.dataset("train")[-1] == dataset[-1], "Training data changed")
    if args.select:
        champs = choose(state["rows"], caps)
        dump(CHAMPIONS, champs)
        print("CHAMPIONS", *champs, flush=True)


def main():
    def shutdown(sig,frame):
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,shutdown)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=ROOT / "trials.json")
    p.add_argument("--output", type=Path, default=ROOT / "train.json")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--ids", help="Comma-separated training IDs. Default uses up to eight views at stride 13.")
    p.add_argument("--select", action="store_true", help="Require a base and search winner at every cap")
    a = p.parse_args()
    try:
        n = ev.COUNT["train"]
        ids = sorted(map(int, a.ids.split(","))) if a.ids is not None else list(range(0, min(n, 104), 13))
        check(ids and 0 <= min(ids) and max(ids) < n and len(set(ids)) == len(ids), "Invalid training IDs")
        check(a.workers > 0, "Use positive workers")
        schedule(a, ids)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
