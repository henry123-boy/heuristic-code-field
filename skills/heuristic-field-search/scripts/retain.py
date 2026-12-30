"""Keep a trusted, predeclared program as a control in a same-data study."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n")
    tmp.replace(path)


def retain(work, source, names):
    if source.resolve() == work.resolve():
        raise ValueError("Use separate work and control directories")
    if any((work / f).exists() for f in ("controls.json","data/val","data/test","plan.lock.json")):
        raise ValueError("Register controls after init and before fitting")
    cfg = read(work / "experiment.json")
    prior = read(source / "experiment.json")
    plan = read(source / "plan.lock.json")
    if plan["contract"] != digest(source / "experiment.json") or not plan["strict"]:
        raise ValueError("Expected a strictly frozen source study")
    if any(cfg[k] != prior[k] for k in ("scene","format","counts","renderer_sha256")):
        raise ValueError("Different scene or protocol")
    if read(work / "train-source.json") != read(source / "train-source.json"):
        raise ValueError("Different training data")
    if cfg["history"] == "fresh" and (prior["history"] != "fresh" or
        any((source / f).exists() for f in ("data/val","data/test","test-lock.json","validation-choice.json"))):
        raise ValueError("An evaluated or replay source needs replay history")
    dest = work / "incumbents.json"
    pending = {}
    for name in names:
        if not re.fullmatch("[A-Za-z0-9_-]+", name) or name not in plan["models"]:
            raise ValueError("Unknown control")
        old = plan["models"][name]
        cap = old["cap_B"]
        if cap not in cfg["caps"] or str(cap) in pending:
            raise ValueError("Choose one source file per applicable cap")
        src = source / "models" / name
        obj = read(src / "freeze.json")
        if (digest(src / "freeze.json") != old["freeze"] or obj["sha256"] != digest(src / "world.py")
            or obj["renderer_sha256"] != cfg["renderer_sha256"] or obj["model"] != name
            or obj["cap_B"] != cap or not 0 < obj["bytes"] == (src / "world.py").stat().st_size <= cap):
            raise ValueError("Control or metadata changed")
        pending[str(cap)] = dict(family="base",cap_B=cap,algorithm="retained",variant=0,
                                 source=name,sha256=obj["sha256"],bytes=obj["bytes"])
    if dest.exists() and read(dest) != pending:
        raise ValueError("Registered controls cannot change")
    for k, row in pending.items():
        folder = work / "models" / ("A"+k)
        folder.mkdir(exist_ok=True)
        target = folder / "world.py"
        if target.exists() and digest(target) != row["sha256"]:
            raise ValueError("Destination occupied")
        data = (source / "models" / row["source"] / "world.py").read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("File changed while copying")
        target.write_bytes(data)
        save(folder / "fit.json", dict(spec=row,bytes=len(data),sha256=row["sha256"],retained=True))
    save(dest,pending)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("names",nargs="+")
    args=parser.parse_args()
    retain(args.work,args.source,args.names)
