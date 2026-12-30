#!/usr/bin/env python3
"""Register a reviewed implementation before pilot selection. Never run its code here."""
import argparse, ast, hashlib, json
from pathlib import Path
import re


def admit(root, source, name, sha256, minimum, variants, description):
    if not re.fullmatch("[a-z][a-z0-9_]{0,25}",name):
        raise ValueError("Use a short lowercase identifier")
    if not 1 <= variants <= 8 or not description.strip() or len(description)>300:
        raise ValueError("Supply 1 to 8 variants and a short description")
    if any((root/p).exists() for p in ("extensions.json","decision.json","plan.lock.json","data/val","data/test")):
        raise ValueError("Register implementations before the extensions phase")
    if not (root/"search").is_dir():
        raise ValueError("Initialize the study first")
    caps=json.loads((root/"experiment.json").read_text())["caps"]
    if minimum<1000 or minimum>max(caps):
        raise ValueError("No applicable budget")
    if not source.is_file() or source.is_symlink():
        raise ValueError("Expected a regular reviewed module")
    buf=source.read_bytes()
    expected=hashlib.sha256(buf).hexdigest()
    if sha256!=expected:
        raise ValueError("Module changed since review")
    if not any(isinstance(n,ast.FunctionDef) and n.name=='build' for n in ast.parse(buf).body):
        raise ValueError("Missing build(cap, variant, config)")
    db=root/"registry.json"
    current=json.loads(db.read_text()) if db.exists() else {}
    key="idea_"+name
    item=dict(sha256=expected,minimum=minimum,variants=variants,description=description)
    if key in current and current[key]!=item:
        raise ValueError("Name already registered")
    dest=root/"search"/(key+".py")
    if dest.is_symlink() or (dest.exists() and dest.read_bytes()!=buf):
        raise ValueError("Refusing to overwrite a module")
    if not dest.exists():dest.write_bytes(buf)
    current[key]=item
    temp=db.with_suffix(".pending")
    temp.write_text(json.dumps(current,indent=2,sort_keys=True)+"\n")
    temp.replace(db)
    print("Registered",key,expected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--description",required=True)
    p.add_argument("--minimum",type=int,default=1000)
    p.add_argument("--variants",type=int,default=1)
    try:admit(**vars(p.parse_args()))
    except (ValueError,OSError,SyntaxError) as exc:p.error(str(exc))
