"""Verify the replay rows and paired measurements without importing world.py."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def main():
    first = ROOT.parent
    original = {(r["split"], r["view"], r["model"]): r for r in rows(first / "per-view.csv")}
    entries = rows(ROOT / "per-view.csv")
    table = rows(ROOT / "results.csv")
    expected = {"CP5", "CP10", "CP30", "Free10", "recovered", "slab"}
    check(len(table) == len(expected) and {r["model"] for r in table} == expected, "Programs")
    check(len(entries) == len(expected)*300, "Frame count")
    for result in table:
        name = result["model"]
        cap = int(result["cap_B"])
        source = ROOT / "models" / name
        raw = source / "world.py"
        info = read(source / "freeze.json")
        check(info["bytes"] == int(result["bytes"]) == raw.stat().st_size <= cap, name)
        check(result["sha256"] == digest(raw) == info["sha256"], name)
        check(info["renderer_sha256"] == digest(first / "renderer.py"), name)
        folder = "cpwork" if name.startswith("CP") else "freework" if name == "Free10" else name
        locks = ROOT / "locks" / folder
        plan = read(locks / "plan.lock.json")
        check(digest(source / "freeze.json") == plan["models"][name]["freeze"], name)
        check(digest(locks / "experiment.json") == plan["contract"], name)
        check(read(locks / "experiment.json")["history"] == "replay", name)
        check(read(locks / "train-source.json") == read(first / "train-source.json"), name)
        check(read(locks / "validation-choice.json")["plan"] == digest(locks / "plan.lock.json"), name)
        check(name in read(locks / "test-lock.json")["models"], name)
        for split, n in [("val",100),("test",200)]:
            subset = [r for r in entries if r["model"] == name and r["split"] == split]
            check(sorted(int(r["view"]) for r in subset) == list(range(n)), name)
            diffs = []
            for r in subset:
                ref = original[split, r["view"], "R"+str(cap)]
                check(r["reference_sha256"] == ref["reference_sha256"], name)
                check(r["sha256"] == info["sha256"] and r["protocol"] == info["protocol"], name)
                for k, m in (("psnr","mse"), ("fg","fg_mse")):
                    check(abs(float(r[k])+10*math.log10(float(r[m]))) < 1e-8, name)
                if split == "val" and int(r["view"]) == 13:
                    check(digest(ROOT / "previews" / (name+".png")) == r["pred_sha256"], name)
                diffs.append(float(r["psnr"])-float(ref["psnr"]))
            for k in ("psnr","fg"):
                check(round(statistics.mean(float(r[k]) for r in subset),6) == float(result[split+"_"+k]), name)
            check(round(statistics.mean(diffs),6) == float(result[split+"_delta"]), name)
            check(sum(d > 0 for d in diffs) == int(result[split+"_wins"]), name)
    print("Verified",len(table),"additional programs and",len(entries),"paired observations.")


if __name__ == "__main__":
    main()
