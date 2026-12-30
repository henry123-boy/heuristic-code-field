"""Compile independent controls and exploratory trials into a train-only run sheet."""
from pathlib import Path
import argparse,json


def trial(cap,algorithm,variant,control=False):
    return {"cap_B":cap, "family":"base" if control else "search",
            "algorithm":algorithm, "variant":variant}


def retained():
    p = Path("incumbents.json")
    return json.loads(p.read_text()) if p.exists() else {}


def controls(caps):
    old=retained()
    return {("A" if str(k) in old else "B")+str(k):old.get(str(k),trial(k,"fourier",0,True))
            for k in caps}


def pilots(caps):
    # File ceilings, actual dimensions and resolutions are derived inside each plugin.
    result = {}
    for k in caps:
        if str(k) in retained():
            result[f"B{k}"]=trial(k,"fourier",0)
        result[f"F{k}"]=trial(k,"fourier",1)
        if k >= 5000:
            result[f"V{k}"]=trial(k,"wave",0)
            result[f"W{k}"]=trial(k,"wave",1)
    return result


def registry():
    path = Path("registry.json")
    return json.loads(path.read_text()) if path.exists() else {}


def extensions(caps):
    # Additional architectures proposed by the independent judge.
    result={}
    for k in caps:
        result[f"S{k}"]=trial(k,"siren",0)
        if k>=5000:
            result[f"L{k}"]=trial(k,"reflect",0)
            result[f"D{k}"]=trial(k,"reflect",1)
        for plugin,entry in registry().items():
            if k>=entry["minimum"]:
                for variant in range(entry["variants"]):
                    result[f"{plugin}_{variant}_{k}"]=trial(k,plugin,variant)
    return result


def write(path,plan):
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError(f"Plan changed: {path}")
    path.write_text(json.dumps(plan,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("controls","pilots","extensions"))
    phase=parser.parse_args().phase
    caps=json.loads(Path("experiment.json").read_text())["caps"]
    write(Path(phase+".json"),{"controls":controls,"pilots":pilots,"extensions":extensions}[phase](caps))
