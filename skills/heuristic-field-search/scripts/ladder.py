#!/usr/bin/env python3
"""Audit per-view CSVs. Select budget winners on validation, then join frozen replays."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import statistics as st
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, split, count, root=None):
    """One protocol per input. Missing or mismatched views invalidate paired scores."""
    models = {}
    protocols = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        require(len(header) == len(set(header)) and all(h and h.strip() == h for h in header),
                f"{path}: duplicate, empty or padded column name")
        fields = set("protocol split model recipe bytes sha256 view psnr fg".split())
        if root:
            fields.add("artifact")
        require(fields <= set(reader.fieldnames or []), f"{path}: missing {fields - set(reader.fieldnames or [])}")
        for line, row in enumerate(reader, 2):
            where = f"{path}:{line}"
            require(None not in row and None not in row.values(), f"{where}: wrong column count")
            require(all(row[k] and row[k] == row[k].strip() for k in fields),
                    f"{where}: blank or padded field")
            require(row["split"] == split, f"{where}: expected split {split}")
            name, view = row["model"], row["view"]
            protocols.add(row["protocol"])
            size, sha = int(row["bytes"]), row["sha256"]
            require(size > 0 and re.fullmatch("[0-9a-f]{64}", sha), f"{where}: bad bytes or SHA-256")
            meta = (row["recipe"], size, sha, row.get("artifact"))
            if name not in models:
                if root:
                    f = (root / row["artifact"]).resolve()
                    require(root.resolve() in f.parents, f"{where}: artifact outside root")
                    require(f.stat().st_size == size and hashlib.sha256(f.read_bytes()).hexdigest() == sha,
                            f"{where}: artifact mismatch")
                models[name] = dict(meta=meta, size=size, sha=sha, recipe=row["recipe"], scores={})
            m = models[name]
            require(m["meta"] == meta, f"{where}: changed model metadata")
            require(view not in m["scores"], f"{where}: duplicate view {view} for {name}")
            pair = float(row["psnr"]), float(row["fg"])
            require(all(map(math.isfinite, pair)), f"{where}: non-finite score")
            m["scores"][view] = pair
    require(len(protocols) == 1, f"{path}: expected exactly one protocol")
    require(count and count > 0, f"{path}: specify a positive view count")
    first = next(iter(models.values()))["scores"].keys()
    seen = {}
    for name, m in models.items():
        scores = m["scores"]
        require(len(scores) == count and scores.keys() == first, f"{name}: view count or IDs differ")
        if m["sha"] in seen:
            prev = models[seen[m["sha"]]]
            require(prev["scores"] == scores and prev["size"] == m["size"],
                    f"{name}: same file hash with conflicting data")
        seen[m["sha"]] = name
        m["mean"] = st.fmean(p for p, _ in scores.values())
        m["fg"] = st.fmean(f for _, f in scores.values())
    return protocols.pop(), models


def choose(models, caps, recipe):
    pool = [k for k, m in models.items() if not recipe or m["recipe"] == recipe]
    require(pool, "no matching recipe")
    if not caps:
        require(recipe, "use --caps for an envelope or --recipe for raw points")
        return [("", k) for k in sorted(pool, key=lambda k: (models[k]["size"], k))]
    require(0 < min(caps) and sorted(set(caps)) == caps, "caps must be positive, strictly increasing")
    result = []
    for cap in caps:
        legal = [k for k in pool if models[k]["size"] <= cap]
        key = lambda k: (-models[k]["mean"], models[k]["size"], k)
        result.append((cap, min(legal, key=key) if legal else None))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("--views", required=True, type=int)
    p.add_argument("--root", type=Path, help="validate artifact paths under this root")
    p.add_argument("--caps", nargs="+", type=int, help="increasing byte caps")
    p.add_argument("--recipe", help="restrict to a recipe, keep raw points if --caps is absent")
    p.add_argument("--threshold", default=28., type=float)
    p.add_argument("--test", type=Path, help="optional, only frozen winners are allowed")
    p.add_argument("--test-views", type=int)
    a = p.parse_args()
    require(math.isfinite(a.threshold), "threshold must be finite")
    require(bool(a.test) == (a.test_views is not None), "pair --test with --test-views")
    protocol, val = read(a.val, "val", a.views, a.root)
    picks = choose(val, a.caps, a.recipe)
    test = {}
    if a.test:
        require(a.caps, "join test scores only to validation-selected caps")
        ident, test = read(a.test, "test", a.test_views, a.root)
        require(ident == protocol, "test protocol differs from validation")
        require(set(test) == {k for _, k in picks if k}, "test must match the frozen winner set, supply the full list of frozen caps")
        for k in test:
            require(val[k]["meta"] == test[k]["meta"], f"{k}: replay changed the program")
    columns = ["protocol", "cap_B", "model", "recipe", "bytes", "sha256", "val_dB", "val_fg",
               "val_p10", "threshold_dB", "val_hits", "val_n", "val_mean_ge_threshold", "delta_B", "delta_val",
               "wins", "ties", "losses", "dB_per_kB", "dB_per_doubling"]
    if test:
        columns += ["test_dB", "test_fg", "test_hits", "test_n", "test_mean_ge_threshold"]
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    last = None
    for cap, key in picks:
        row = dict(protocol=protocol, cap_B=cap, model=key or "")
        if key:
            m = val[key]
            values = sorted(v[0] for v in m["scores"].values())
            row.update(recipe=m["recipe"], bytes=m["size"], sha256=m["sha"], val_dB=m["mean"],
                       val_fg=m["fg"], val_p10=values[math.ceil(.1 * a.views) - 1],
                       threshold_dB=a.threshold, val_mean_ge_threshold=int(m["mean"] >= a.threshold),
                       val_hits=sum(v >= a.threshold for v in values), val_n=a.views)
            if last:
                db = m["mean"] - last["mean"]
                step = m["size"] - last["size"]
                diffs = [v[0] - last["scores"][i][0] for i, v in m["scores"].items()]
                row.update(delta_B=step, delta_val=db, wins=sum(d > 0 for d in diffs),
                           ties=diffs.count(0), losses=sum(d < 0 for d in diffs))
                if step > 0:
                    row.update(dB_per_kB=1000 * db / step,
                               dB_per_doubling=db / math.log2(m["size"] / last["size"]))
            if test:
                t = test[key]
                row.update(test_dB=t["mean"], test_fg=t["fg"], test_n=a.test_views,
                           test_mean_ge_threshold=int(t["mean"] >= a.threshold),
                           test_hits=sum(v[0] >= a.threshold for v in t["scores"].values()))
            last = m
        writer.writerow(row)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as error:
        sys.exit(str(error))
