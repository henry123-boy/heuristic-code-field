"""Replay a frozen NeRF Synthetic field with the unmodified 1,810-byte Lego renderer.

Use one fresh background process per model. Examples from the kit directory:
  python evaluate.py A5 train --ids 0,13
  python evaluate.py A5 val --freeze --cap 5000 --recipe frozen --only-freeze
  python evaluate.py A5 val
  python compare.py --lock-test A5 B5
  python evaluate.py A5 test
"""
import argparse
import csv
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
RENDERER = ROOT / "renderer.py"
RENDER_SHA = "e00a64e51bdb1ed5500c48a411f467a8b4938356e023ebce7bec102f1248d31e"
LOCK = ROOT / "test-lock.json"
COUNT = {"train": 100, "val": 100, "test": 200}
COLUMNS = "protocol split model recipe bytes sha256 view psnr fg artifact cap_B mse fg_mse pred_sha256 reference_sha256 blank".split()
PROTOCOL = "__SCENE__-800-cycles8-white-raw-png-meanPSNR-field-" + RENDER_SHA[:12]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def read(path):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            check(k not in obj, f"Duplicate JSON key {k!r} in {path}")
            obj[k] = v
        return obj
    return json.loads(path.read_text(), object_pairs_hook=unique)


def store(path, text):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf8")
    os.replace(tmp, path)


def dump(path, obj, new=False):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if new:
        with path.open("x") as f:
            f.write(text)
    else:
        store(path, text)


def directory(name):
    check(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", name), "Invalid model name")
    return ROOT / "models" / name


def world_info(name):
    path = directory(name) / "world.py"
    code = path.read_bytes()
    check(digest(RENDERER) == RENDER_SHA, "Shared renderer has changed")
    info = dict(protocol=PROTOCOL, model=name, bytes=len(code), sha256=sha(code),
                artifact=str(path.relative_to(ROOT)), renderer_sha256=RENDER_SHA,
                evaluator_sha256=digest(Path(__file__)))
    return info, code


def frozen(name):
    info, code = world_info(name)
    lock = read(directory(name) / "freeze.json")
    check(all(lock[k] == v for k, v in info.items()), f"{name} differs from its freeze")
    check(0 < info["bytes"] <= lock["cap_B"], f"{name} exceeds declared budget")
    return lock, code


def freeze(args):
    mp = directory(args.model) / "freeze.json"
    info, _ = world_info(args.model)
    if not mp.exists():
        check(not (ROOT / "plan.lock.json").exists(), "Entrant list frozen")
        check(not LOCK.exists(), "Test list already locked, cannot introduce another candidate")
        check(args.cap and 0 < info["bytes"] <= args.cap, "Supply --cap BYTES. Over-budget or empty file.")
        recipe = args.recipe or args.model
        check(recipe == recipe.strip(), "Invalid recipe")
        dump(mp, dict(**info, cap_B=args.cap, recipe=recipe, frozen_at=now()), new=True)
    lock, _ = frozen(args.model)
    check(args.cap in (None, lock["cap_B"]) and args.recipe in (None, lock["recipe"]),
          "Existing freeze has different recipe or budget")
    print("FROZEN", args.model, lock["bytes"], lock["sha256"], flush=True)


def test_permission(name):
    group = read(LOCK)
    check(group["protocol"] == PROTOCOL and name in group["models"], "Model absent from test list")
    record = group["models"][name]
    val = ROOT / "results" / name / "val"
    check(record["freeze_sha256"] == digest(directory(name) / "freeze.json") and
          record["val_summary_sha256"] == digest(val / "summary.json") and
          record["val_scores_sha256"] == digest(val / "per-view.csv"),
          "Model freeze or validation record changed since test lock")
    return digest(LOCK)


def dataset(split):
    import numpy as np
    root = (ROOT / "data" / split).resolve()
    path = root / f"transforms_{split}.json"
    meta = read(path)
    frames = meta["frames"]
    check(len(frames) == COUNT[split], "Wrong frame count")
    cameras, files, hashes = [], [], []
    for i, frame in enumerate(frames):
        t = np.asarray(frame["transform_matrix"], dtype=np.float32)
        check(t.shape == (4, 4) and np.isfinite(t).all() and
              np.allclose(t[3], [0, 0, 0, 1]) and np.linalg.norm(t[:3, 3]) > 0, f"Bad pose {i}")
        p = (root / frame["file_path"]).with_suffix(".png").resolve()
        check(p.parent == root / split and p.name == f"r_{i}.png", f"Unexpected reference path {p}")
        files.append(p)
        cameras.append(t[:3])
        hashes.append(digest(p))
    focal = 400 / math.tan(float(meta["camera_angle_x"]) / 2)
    check(0 < focal < 1e6, "Invalid focal length")
    return cameras, focal, files, hashes, sha((digest(path) + "".join(hashes)).encode())


def module_from_bytes(name, path, source):
    # Execute the bytes we hashed, bypassing stale Python bytecode caches.
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def audit_queries(world):
    import numpy as np
    rng = np.random.default_rng(6153)
    n = 512
    size = np.asarray(world.N if hasattr(world, "N") else np.array(world.grid().shape) - 1)
    check(size.shape == (3,) and (size > 0).all(), "Invalid grid shape")
    points = rng.uniform(.002, .998, (n, 3)) * size
    xyz = np.asarray(world.pos(points))
    angles = rng.uniform([-math.pi, 0.0], [math.pi, math.pi], (n, 2))
    s, base, directional = world.values(points)
    s = np.asarray(s).reshape(n)
    errs = []
    for i, (a, b) in enumerate(angles):
        d = np.array([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)])
        coeff = directional[i:i+1] if np.ndim(directional) else directional
        rgb = np.asarray(world.color(base[i:i+1], coeff, d)).reshape(3)
        y = np.r_[s[i], rgb]
        z = np.asarray(world.P(*xyz[i], a, b)).reshape(4)
        check(np.allclose(z, y, rtol=2e-5, atol=2e-5), f"Scalar vs batch mismatch at sample {i}: {z} {y}")
        check(np.isfinite(y).all() and (rgb >= -1e-6).all() and (rgb <= 1+1e-6).all(),
              f"Bad field at sample {i}")
        errs.append(float(np.max(np.abs(z-y))))
    return dict(seed=6153, count=n, max_abs_diff=max(errs))


def measure(pred_path, ref_path, ref_sha):
    from PIL import Image
    import numpy as np
    truth = ref_path.read_bytes()
    check(sha(truth) == ref_sha, "Reference changed while rendering")
    with Image.open(io.BytesIO(truth)) as im:
        check(im.mode == "RGBA" and im.size == (800, 800), "Expected native RGBA reference")
        rgba = np.asarray(im, dtype=np.float64) / 255.
    target = 1 + (rgba[..., :3] - 1) * rgba[..., 3:]
    pred_bytes = pred_path.read_bytes()
    with Image.open(io.BytesIO(pred_bytes)) as im:
        check(im.size == (800, 800), "Prediction must be 800x800")
        pred = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.
    e = ((target - pred) ** 2).mean(axis=2)
    mask = rgba[..., 3] > .5
    check(mask.any(), "Empty reference foreground")
    mse, fg_mse = float(e.mean()), float(e[mask].mean())
    check(mse > 0 and fg_mse > 0, "Perfect frame requires explicit PSNR handling")
    return dict(mse=mse, fg_mse=fg_mse, psnr=-10*math.log10(mse), fg=-10*math.log10(fg_mse),
                pred_sha256=sha(pred_bytes), reference_sha256=ref_sha, blank=int(np.min(pred) >= .999))


def csv_text(columns, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def scores_csv(path, key, ids, references=None):
    done = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        check(reader.fieldnames == COLUMNS, "Incorrect score header")
        for row in reader:
            check(None not in row and None not in row.values() and
                  all(row[k] == str(v) for k, v in key.items()), "Incorrect score metadata")
            i = int(row["view"])
            check(i in ids and i not in done, "Unexpected or duplicate score ID")
            check(references is None or row["reference_sha256"] == references[i], "Changed reference")
            for col, m in [("psnr", "mse"), ("fg", "fg_mse")]:
                p = float(row[col])
                check(math.isfinite(p) and abs(p + 10*math.log10(float(row[m]))) < 1e-8, "Invalid PSNR")
            done[i] = row
    return done


def stats(rows):
    vals = sorted(float(r["psnr"]) for r in rows)
    return dict(n=len(vals), psnr=statistics.mean(vals), fg=statistics.mean(float(r["fg"]) for r in rows),
                p10=vals[math.ceil(.10*len(vals))-1], minimum=vals[0],
                ge28=sum(x >= 28 for x in vals), ge30=sum(x >= 30 for x in vals),
                blanks=sum(int(r["blank"]) for r in rows))


def key_for(info, split):
    return dict(split=split, **{k: info[k] for k in "protocol model recipe bytes sha256 artifact cap_B".split()})


def run(args):
    name, split = args.model, args.split
    check(not args.ids or split=="train","Only training previews may use a subset")
    if args.freeze or args.only_freeze:
        check(split == "val", "Freeze the validation model before testing")
        freeze(args)
        if args.only_freeze:
            return
    if split != "train":
        ledger = read(ROOT / "plan.lock.json")
        check(name in ledger["models"], "Not registered")
        check(digest(directory(name)/"freeze.json")==ledger["models"][name]["freeze"],"Freeze changed")
        check(digest(ROOT/"experiment.json")==ledger["contract"],"Contract changed")
        check(all(digest(ROOT/f)==sig for f,sig in ledger["engine"].items()),"Engine changed")
    if split == "train":
        check(args.ids, "Use train --ids 0,13 for train-only previews")
        info, source = world_info(name)
        info.update(recipe=args.recipe or name, cap_B=args.cap or info["bytes"])
    else:
        info, source = frozen(name)
        check(args.cap in (None, info["cap_B"]) and args.recipe in (None, info["recipe"]), "Freeze mismatch")
    lock_hash = test_permission(name) if split == "test" else None
    ids = sorted(map(int, args.ids.split(","))) if args.ids else list(range(COUNT[split]))
    check(ids and len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < COUNT[split], "Invalid view IDs")
    label = ("preview-" + split + "-" + "-".join(map(str, ids))) if args.ids else split
    if split == "train":
        label += "-" + info["sha256"][:12]
    out = ROOT / "results" / name / label
    preview, raw = out / "preview", out / "raw"
    for folder in (preview, raw):
        folder.mkdir(parents=True, exist_ok=True)
    filelock = (out / ".lock").open("a+")
    fcntl.flock(filelock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    key = key_for(info, split)
    import numpy as np
    import bpy
    check(np.__version__ == "1.26.4" and bpy.app.version[:2] == (4, 3) and bpy.app.background,
          f"Expected background bpy 4.3 and numpy 1.26.4, got {bpy.app.version_string} and {np.__version__}")
    cameras, focal, refs, hashes, data_sha = dataset(split)
    runinfo = dict(**key, dataset_sha256=data_sha, renderer_sha256=RENDER_SHA, test_lock_sha256=lock_hash,
                   evaluator_sha256=info["evaluator_sha256"], ids=ids, preview_only=bool(args.ids),
                   numpy=np.__version__, bpy=bpy.app.version_string)
    manifest = out / "run.json"
    if manifest.exists():
        check(read(manifest) == runinfo, "Output directory belongs to a different evaluation")
    else:
        dump(manifest, runinfo, new=True)
    csvfile, summary = out / "per-view.csv", out / "summary.json"
    done = scores_csv(csvfile, key, ids, hashes) if csvfile.exists() else {}
    if summary.exists():
        final = read(summary)
        check(len(done) == len(ids) and digest(csvfile) == final["scores_sha256"] and
              digest(manifest) == final["manifest_sha256"], "Result changed after completion")
        print("ALREADY COMPLETE", name, split, final["psnr"], flush=True)
        return
    start = time.monotonic()
    world = module_from_bytes("world", directory(name) / "world.py", source)
    report = audit_queries(world)
    renderer_bytes = RENDERER.read_bytes()
    check(sha(renderer_bytes) == RENDER_SHA, "Incorrect renderer")
    renderer = module_from_bytes("renderer", RENDERER, renderer_bytes)
    print("QUERIES", name, report, flush=True)
    keep = set(ids) if args.ids else {0, 13, 26, 70, 99, 150, 199}

    def pending():
        for i in ids:
            if i in done:
                continue
            p = raw / f"{i}.png"
            if p.exists():
                p.unlink()
            # The frozen renderer writes the frame before requesting the next pose.
            yield i, cameras[i]
            scene = bpy.context.scene
            check(scene.render.engine == "CYCLES" and scene.cycles.samples == 8 and
                  scene.view_settings.view_transform == "Raw" and scene.render.resolution_percentage == 100,
                  "Unexpected render settings")
            row = dict(**key, view=i, **measure(p, refs[i], hashes[i]))
            if i in keep:
                os.replace(p, preview / p.name)
            else:
                p.unlink()
            done[i] = row
            store(csvfile, csv_text(COLUMNS, [done[j] for j in sorted(done)]))
            print("FRAME", name, split, len(done), "/", len(ids), i, round(row["psnr"], 5),
                  round(row["fg"], 5), round(time.monotonic()-start, 2), flush=True)

    if len(done) != len(ids):
        renderer.render(pending(), focal, str(raw) + "/")
    check(set(done) == set(ids), "Incomplete render")
    if split != "train":
        check(info == frozen(name)[0], "Model changed during replay")
    if split == "test":
        check(lock_hash == test_permission(name), "Test lock changed")
    final = dict(**runinfo, **stats(list(done.values())), queries=report, scores_sha256=digest(csvfile),
                 manifest_sha256=digest(manifest), finished_at=now(), last_process_seconds=time.monotonic()-start)
    dump(summary, final)
    print("COMPLETE", name, split, final["n"], final["psnr"], final["fg"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("split", choices=COUNT)
    p.add_argument("--ids", help="Comma-separated preview view IDs kept separate from the full score")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--only-freeze", action="store_true")
    p.add_argument("--cap", type=int, help="Maximum file size in bytes")
    p.add_argument("--recipe")
    args = p.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    run(args)
