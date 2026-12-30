"""Verify an exported surface study using only the Python standard library.

This checks recorded errors, hashes, split coverage and validation selection.
It does not execute field programs, rerender pixels or attest training provenance.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent
RENDER_SHA = "e00a64e51bdb1ed5500c48a411f467a8b4938356e023ebce7bec102f1248d31e"
MEASUREMENTS = "model split view psnr fg mse fg_mse pred_sha256 reference_sha256".split()
ORIGINAL = "protocol split model recipe bytes sha256 view psnr fg artifact cap_B mse fg_mse pred_sha256 reference_sha256 blank".split()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    def unique(items):
        d = dict(items)
        require(len(d) == len(items), f"Duplicate JSON key in {p}")
        return d
    return json.loads(p.read_text(encoding="utf8"), object_pairs_hook=unique)


def rows(p):
    with p.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream, strict=True))


def raw_hash(frames, info):
    """Recreate the exact per-model CSV that the evaluator locked before merging."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=ORIGINAL, lineterminator="\n")
    writer.writeheader()
    for r in frames:
        writer.writerow({k: r[k] if k in r else info[k] for k in ORIGINAL})
    return hashlib.sha256(output.getvalue().encode()).hexdigest()


def check_models(root, contract, plan, lock, entrants):
    caps = contract["caps"]
    require(caps and sorted(set(caps)) == caps and all(type(c) is int and c > 0 for c in caps), "Bad caps")
    slots = {(v["family"], v["cap_B"]): k for k, v in entrants.items()}
    expected = {(family, cap) for family in ("base", "search") for cap in caps}
    require(set(slots) == expected and len(slots) == len(entrants), "Missing or duplicate family/cap")
    require(plan["strict"] and set(entrants) == set(plan["models"]) == set(lock["models"]), "Invalid plan")
    require(plan["contract"] == digest(root / "experiment.json"), "Experiment changed")
    require(contract["renderer_sha256"] == plan["engine"]["renderer.py"] == digest(root / "renderer.py")
            == RENDER_SHA, "Renderer changed")
    require(lock["protocol"] == f'{contract["scene"]}-800-cycles8-white-raw-png-meanPSNR-field-{RENDER_SHA[:12]}',
            "Wrong protocol")
    infos = {}
    for name, spec in entrants.items():
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name), "Invalid model name")
        folder = root / "models" / name
        field = folder / "world.py"
        stamp = folder / "freeze.json"
        freeze = read(stamp)
        record = lock["models"][name]
        require(plan["models"][name] == dict(**spec, freeze=digest(stamp))
                and record["freeze_sha256"] == digest(stamp), f"Invalid freeze for {name}")
        require(0 < field.stat().st_size == record["bytes"] <= spec["cap_B"] == record["cap_B"]
                and digest(field) == record["sha256"], f"Incorrect size, cap or digest for {name}")
        info = dict(protocol=lock["protocol"], model=name, recipe=spec["family"], bytes=record["bytes"],
                    sha256=record["sha256"], artifact=f"models/{name}/world.py", cap_B=spec["cap_B"],
                    renderer_sha256=RENDER_SHA, evaluator_sha256=plan["engine"]["evaluate.py"])
        require(all(freeze[k] == v for k, v in info.items()), f"Inconsistent field metadata for {name}")
        infos[name] = dict(**info, blank=0)
    require(len({v["sha256"] for v in infos.values()}) == len(infos), "Duplicate fields")
    return slots, infos


def summarize(root):
    cfg, plan, lock, entrants, choice, evidence = (
        read(root / f"{k}.json") for k in ("experiment", "plan.lock", "test-lock", "entrants",
                                          "validation-choice", "evidence"))
    slots, infos = check_models(root, cfg, plan, lock, entrants)
    require(digest(root / "plan.lock.json") == choice["plan"], "Selection changed plan")
    require(digest(root / "test-lock.json") == evidence["test_lock_sha256"], "Test lock changed")
    require(digest(root / "camera.json") == evidence["camera_sha256"], "Camera changed")
    require(digest(root / "replay.py") == evidence["replay_sha256"], "Replay code changed")
    counts = {s: cfg["counts"][s] for s in ("val", "test")}
    require(all(type(n) is int and n > 0 for n in counts.values()), "Bad view counts")
    preview = 13 if counts["val"] > 13 else 0
    require(read(root / "camera.json")["source_view"] == preview, "Preview index changed")
    data, refs = {}, {}
    for r in rows(root / "per-view.csv"):
        name, s, i = r["model"], r["split"], int(r["view"])
        key = (name, s, i)
        require(list(r) == MEASUREMENTS and name in infos and s in counts and 0 <= i < counts[s]
                and key not in data, f"Invalid or duplicate record {key}")
        for k in ("reference_sha256", "pred_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", r[k]), f"Invalid {k} for {key}")
        require(refs.setdefault((s, i), r["reference_sha256"]) == r["reference_sha256"],
                f"Reference mismatch at {key}")
        for value, err in (("psnr", "mse"), ("fg", "fg_mse")):
            mse = float(r[err])
            require(0 < mse <= 1 and abs(float(r[value]) + 10 * math.log10(mse)) < 1e-8,
                    f"Bad {value} at {key}")
        if s == "val" and i == preview:
            require(digest(root / "previews" / f"{name}.png") == r["pred_sha256"], f"Preview changed for {name}")
        data[key] = r
    require(len(data) == len(infos) * sum(counts.values()), "Incomplete scores")
    require(lock["val_dataset_sha256"] == evidence["val"]["dataset_sha256"], "Validation dataset changed")
    for s, n in counts.items():
        raw = evidence[s]["transforms_sha256"] + "".join(refs[s, i] for i in range(n))
        require(hashlib.sha256(raw.encode()).hexdigest() == evidence[s]["dataset_sha256"], f"Bad {s} dataset")
    table = {}
    for (family, cap), name in sorted(slots.items(), key=lambda pair: pair[0][::-1]):
        info = infos[name]
        row = dict(model=name, family=family, cap_B=cap, bytes=info["bytes"], sha256=info["sha256"])
        for s, n in counts.items():
            frames = [data[name, s, i] for i in range(n)]
            sha = raw_hash(frames, info)
            require(sha == evidence[s]["scores_sha256"][name], f"Changed {s} scores of {name}")
            vals = [float(r["psnr"]) for r in frames]
            ref = [float(data[slots["base", cap], s, i]["psnr"]) for i in range(n)]
            row[f"{s}_psnr"] = statistics.mean(vals)
            row[f"{s}_fg"] = statistics.mean(float(r["fg"]) for r in frames)
            row[f"{s}_p10"] = sorted(vals)[math.ceil(.1 * n) - 1]
            row[f"{s}_delta_vs_base"] = row[f"{s}_psnr"] - statistics.mean(ref)
            row[f"{s}_wins_vs_base"] = sum(x > y for x, y in zip(vals, ref))
            if s == "val":
                record = lock["models"][name]
                require(sha == choice["val_scores"][name] == record["val_scores_sha256"] and
                        all(row[k] == record[k] for k in ("val_psnr", "val_fg")), f"Bad lock for {name}")
        table[name] = row

    picks, frontier = [], []
    for family in ("*", "base", "search"):
        for cap in cfg["caps"]:
            eligible = [r for r in table.values() if (family == "*" or r["family"] == family) and r["bytes"] <= cap]
            best = min(eligible, key=lambda r: (-r["val_psnr"], r["bytes"], r["model"]))
            pick = dict(family=family, cap_B=cap, model=best["model"])
            picks.append(pick)
            summary = dict(**pick, bytes=best["bytes"], slack_B=cap - best["bytes"], sha256=best["sha256"])
            for s, n in counts.items():
                for k in ("psnr", "fg", "p10"):
                    summary[f"{s}_{k}"] = best[f"{s}_{k}"]
                summary[f"{s}_n"] = n
            frontier.append({k: str(v) for k, v in summary.items()})
    require(choice["choices"] == picks and rows(root / "frontier.csv") == frontier,
            "Frontier disagrees with validation selection")
    return [{k: f"{v:.6f}" if isinstance(v, float) else str(v) for k, v in row.items()} for row in table.values()]


def verify(root=ROOT):
    table = summarize(root)
    require(rows(root / "results.csv") == table, "Summary differs from the per-view scores")
    print(f"Verified {len(table)} programs and {len(rows(root / 'per-view.csv'))} measurements.")
    return table


if __name__ == "__main__":
    for row in verify():
        print(row["model"], row["bytes"], "B", row["val_psnr"], "val", row["test_psnr"], "test")
