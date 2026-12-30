"""Recompute the published Chair tables from the per-view CSV, without Blender."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RENDER_SHA = "e00a64e51bdb1ed5500c48a411f467a8b4938356e023ebce7bec102f1248d31e"
SPLITS = {"val": 100, "test": 200}
FAMILIES = {"A": "CP-transfer", "B": "CP-adapted", "C": "hinge", "D": "oriented"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(file):
    with (ROOT / file).open(newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    sha = hashlib.sha256((ROOT.parent / "renderer.py").read_bytes()).hexdigest()
    require(sha == RENDER_SHA, "Unexpected renderer")
    plan = json.loads((ROOT / "entrants.json").read_text())
    require(set(plan) == {f + k for f in FAMILIES for k in ("5","10","30")}, "Unexpected models")
    data, refs = {}, {}
    for item in rows("per-view.csv"):
        model, split, view = item["model"], item["split"], int(item["view"])
        require(model in plan and split in SPLITS and 0 <= view < SPLITS[split], "Invalid view")
        key = (model, split, view)
        require(key not in data, f"Duplicate view {key}")
        ref = item["reference_sha256"]
        require(refs.setdefault((split, view),ref) == ref, f"Different reference for {key}")
        for score, err in (("psnr", "mse"), ("fg", "fg_mse")):
            db = -10 * math.log10(float(item[err]))
            require(math.isclose(db, float(item[score]), abs_tol=1e-8), f"Invalid {score} for {key}")
        data[key] = item
    summary = []
    for model, entry in plan.items():
        buf = (ROOT / "models" / model / "world.py").read_bytes()
        sha = hashlib.sha256(buf).hexdigest()
        cap = 1000 * int(model[1:])
        require(0 < len(buf) <= cap == entry["cap_B"] and entry["family"] == model[0], f"Invalid cap for {model}")
        row = dict(model=model,family=FAMILIES[model[0]],cap_B=cap,bytes=len(buf),sha256=sha)
        for split, n in SPLITS.items():
            frames = [data[model, split, i] for i in range(n)]
            vals = [float(r["psnr"]) for r in frames]
            fg = [float(r["fg"]) for r in frames]
            ref = [float(data["B" + model[1:],split,i]["psnr"]) for i in range(n)]
            for metric, value in (("psnr",statistics.mean(vals)),("fg",statistics.mean(fg)),
                                  ("p10",sorted(vals)[math.ceil(n*.1)-1]),
                                  ("delta_vs_B",statistics.mean(vals)-statistics.mean(ref))):
                row[f"{split}_{metric}"] = f"{value:.6f}"
            row[f"{split}_wins_vs_B"] = sum(a > b for a,b in zip(vals,ref))
        summary.append({k:str(v) for k,v in row.items()})
    return summary


if __name__ == "__main__":
    recomputed = summarize()
    require(rows("results.csv") == recomputed, "Published table or fields differ from recomputed summary")
    print("Verified 12 programs, renderer and 3,600 score rows. No images rendered.")
    for r in recomputed:
        print(r["model"],r["bytes"],"B",r["val_psnr"],"val",r["test_psnr"],"test")
