"""Lock the validation winners, or compare complete native-resolution NeRF Synthetic runs.

  python compare.py A5 B5 val
  python compare.py --lock-test A5 A10 A30 B5 B10 B30
  python compare.py A5 B5 test

Pairwise deltas always mean B minus A. Test locking does not accept previews.
"""
import argparse
import math
import statistics

from evaluate import (ROOT, LOCK, COUNT, PROTOCOL, check, csv_text, directory, digest,
                       dump, frozen, key_for, now, read, scores_csv, stats, store, test_permission)


def completed(name, split):
    info, _ = frozen(name)
    out = ROOT / "results" / name / split
    manifest = read(out / "run.json")
    summary = read(out / "summary.json")
    key = key_for(info, split)
    ids = list(range(COUNT[split]))
    check(not manifest["preview_only"] and manifest["ids"] == ids and
          all(manifest[k] == v for k, v in key.items()), f"Invalid or partial {name} {split} run")
    check(manifest["renderer_sha256"] == info["renderer_sha256"] and
          manifest["evaluator_sha256"] == info["evaluator_sha256"], "Evaluation code changed")
    if split == "test":
        check(manifest["test_lock_sha256"] == test_permission(name), "Test list changed")
    check(all(summary[k] == v for k, v in manifest.items()) and
          summary["manifest_sha256"] == digest(out / "run.json") and
          summary["scores_sha256"] == digest(out / "per-view.csv"), "Run or scores changed")
    rows = scores_csv(out / "per-view.csv", key, ids)
    check(set(rows) == set(ids), "Incomplete view set")
    values = stats(list(rows.values()))
    check(all(math.isclose(summary[k], v, abs_tol=1e-10) for k, v in values.items()), "Invalid aggregate")
    check(summary["queries"]["count"] >= 512, "Insufficient scalar query checks")
    return summary, rows


def lock_test(names):
    check(names and len(names) == len(set(names)), "Provide unique model names")
    check(not LOCK.exists(), "Test lock already exists")
    check(not (ROOT / "data" / "test").exists() and not (ROOT / "data" / "test.zip").exists(),
          "Lock all selected files before staging test data")
    ledger=read(ROOT/"plan.lock.json")
    check(set(names)==set(ledger["models"]), "Test list must match declared controls")
    models = {}
    protocols = set()
    for name in names:
        s, _ = completed(name, "val")
        val = ROOT / "results" / name / "val"
        check(not s["blanks"], f"{name} has blank validation frames")
        protocols.add((s["dataset_sha256"], s["bpy"], s["numpy"]))
        models[name] = dict(cap_B=s["cap_B"], bytes=s["bytes"], sha256=s["sha256"],
                            val_psnr=s["psnr"], val_fg=s["fg"],
                            freeze_sha256=digest(directory(name) / "freeze.json"),
                            val_scores_sha256=s["scores_sha256"],
                            val_summary_sha256=digest(val / "summary.json"))
    check(len(protocols) == 1, "Incompatible validation runs")
    dump(LOCK, dict(protocol=PROTOCOL, models=models, locked_at=now(),
                    val_dataset_sha256=next(iter(protocols))[0]), new=True)
    print("LOCKED", *names, digest(LOCK), flush=True)


def delta_stats(delta):
    return dict(mean=statistics.mean(delta), median=statistics.median(delta),
                minimum=min(delta), maximum=max(delta), wins=sum(x > 0 for x in delta),
                ties=sum(x == 0 for x in delta), losses=sum(x < 0 for x in delta))


def compare(a, b, split):
    one, left = completed(a, split)
    two, right = completed(b, split)
    for k in ("dataset_sha256", "renderer_sha256", "evaluator_sha256", "numpy", "bpy", "ids", "protocol"):
        check(one[k] == two[k], f"Paired comparison mismatch in {k}")
    matched_cap = one["cap_B"] == two["cap_B"]
    rows = []
    for i in one["ids"]:
        x, y = left[i], right[i]
        check(x["reference_sha256"] == y["reference_sha256"], "Reference images differ")
        p, q, g, h = map(float, (x["psnr"], y["psnr"], x["fg"], y["fg"]))
        rows.append(dict(view=i, a_psnr=p, b_psnr=q, delta=q-p, a_fg=g, b_fg=h, delta_fg=h-g))
    out = ROOT / "results" / "pairs" / (a + "--" + b) / split
    out.mkdir(parents=True, exist_ok=True)
    store(out / "paired.csv", csv_text(list(rows[0]), rows))
    def report(s):
        return {k: s[k] for k in ("model", "recipe", "cap_B", "bytes", "sha256", "psnr", "fg",
                                    "minimum", "p10", "ge28", "ge30", "blanks", "scores_sha256")}
    full = delta_stats([r["delta"] for r in rows])
    fg = delta_stats([r["delta_fg"] for r in rows])
    summary = dict(protocol=PROTOCOL, split=split, n=len(rows), matched_cap=matched_cap,
                   dataset_sha256=one["dataset_sha256"], a=report(one), b=report(two),
                   delta_bytes=two["bytes"]-one["bytes"], b_minus_a=full, b_minus_a_fg=fg,
                   paired_sha256=digest(out / "paired.csv"))
    dump(out / "summary.json", summary)
    lines = [f"# NeRF Synthetic · {split} · {a} vs {b}", "",
             f"{len(rows)} paired 800 × 800 images, RGB on white, foreground alpha above 0.5.",
             "Bytes count each complete world.py. Camera poses and the shared renderer are external.", "",
             "| Model | Cap B | Actual B | Mean dB | FG dB | P10 | ≥28 dB | ≥30 dB | Blank |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in (one, two):
        lines.append(f"| {s['model']} | {s['cap_B']} | {s['bytes']} | {s['psnr']:.5f} | {s['fg']:.5f} | "
                     f"{s['p10']:.5f} | {s['ge28']} | {s['ge30']} | {s['blanks']} |")
    lines += ["", f"**{b} minus {a}** · {summary['delta_bytes']:+d} B", "",
              "| Metric | Mean Δ | Median Δ | Min Δ | Max Δ | Wins | Ties | Losses |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, d in (("Full image", full), ("Foreground", fg)):
        lines.append(f"| {label} | {d['mean']:+.5f} | {d['median']:+.5f} | {d['minimum']:+.5f} | "
                     f"{d['maximum']:+.5f} | {d['wins']} | {d['ties']} | {d['losses']} |")
    if not matched_cap:
        lines += ["", "**Different byte caps.** This comparison describes a change in allocation and capacity."]
    lines += ["", "Views are paired by frame index and reference hash. They are correlated views of one scene.",
              "", "[Per-view differences](paired.csv) · [Program hashes and statistics](summary.json)", ""]
    store(out / "report.md", "\n".join(lines))
    print(split, a, b, len(rows), "delta", full, "foreground", fg, "matched cap", matched_cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-test", action="store_true")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.lock_test:
        lock_test(args.names)
    else:
        check(len(args.names) == 3 and args.names[-1] in ("val", "test"), "Specify A B val or A B test")
        compare(*args.names)
