"""Verify the Drums pilot files, applied decisions and entrant selection."""
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def require(value, description):
    if not value:
        raise ValueError(description)


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def main():
    training = read("train")
    require(training["split"] == "train" and training["ids"] == list(range(0, 100, 13))
            and not training["errors"], "Unexpected preview protocol")
    rows = {r["name"]: r for r in training["rows"]}
    pilots = {**read("controls"), **read("pilots"), **read("extensions")}
    recipes, fits, selected = read("trials"), read("fits"), read("champions")
    require(recipes == {**pilots, **read("refits")}, "Trial plan mismatch")
    require(len(rows) == len(training["rows"]) == 36 and set(rows) == set(recipes) == set(fits),
            "Incomplete training archive")
    with (ROOT / "training.csv").open() as f:
        summary = list(csv.DictReader(f))
    require(len(summary) == len(rows) and {r["model"] for r in summary} == set(rows), "Missing trial")
    for entry in summary:
        name = entry["model"]
        r, fit = rows[name], fits[name]
        frozen = name in selected
        base = ROOT.parent / "models" if frozen else ROOT / "alternatives"
        raw = (base / name / "world.py").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == r["sha256"] == fit["sha256"], name)
        require(len(raw) == r["bytes"] == int(entry["bytes"]) == fit["bytes"] <= r["cap_B"], name)
        require(fit["spec"] == recipes[name] and len(raw) > 0, name)
        require(entry["preview_dB"] == f"{r['psnr']:.6f}" and int(entry["frozen"]) == frozen, name)
        require(r["cap_B"] == fit["spec"]["cap_B"] and r["family"] == fit["spec"]["family"], name)
    chosen = {}
    for k in [1000, 5000, 10000, 20000, 30000]:
        for family in ["base", "search"]:
            pool = [r for r in rows.values() if r["family"] == family and r["cap_B"] == k]
            best = min(pool, key=lambda r: (-r["psnr"], r["bytes"], r["name"]))
            chosen[best["name"]] = dict(family=family, cap_B=k)
    require(chosen == read("../entrants") and set(chosen) == set(selected), "Selection mismatch")
    for name in chosen:
        require(all(rows[name][k] == v for k, v in selected[name].items()), name)
    review = (ROOT / "proposals/review1.txt").read_text()
    message, = re.findall(r"```json\s*(\{.*?\})\s*```", review, re.S)
    actions = json.loads(message)["actions"]
    require(read("decision") == {"policy": "external", "actions": actions}, "Changed review")
    for a in actions:
        parent = pilots[a["parent"]]
        spec = recipes["R" + str(parent["cap_B"])]
        require(spec["algorithm"] == parent["algorithm"] and spec["seed"] == 809, spec)
        require(all(spec[k] == a[k] for k in ("parent", "mask_weight", "lr_scale", "variant")), spec)
        require(spec["steps"] == [round(n * a["steps_scale"]) for n in (2400, 6000, 1400)], spec)
    print("Verified 36 exported fields, 5 reviewer actions and 10 frozen selections.")


if __name__ == "__main__":
    main()
