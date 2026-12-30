"""Fit one reviewed algorithm or a group, with a measured source-byte cap."""
import argparse, hashlib, importlib, json, os, re, time
from pathlib import Path
import numpy as np
import torch
from optim import solve, raystep, observations, Targets, vec

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def box():
    scene = load("fit/observations.json")
    low, high = np.array(scene["lower"]), np.array(scene["upper"])
    if not np.all(low < high):
        raise ValueError("Degenerate hull")
    return dict(center=np.round((low+high)/2, 3).tolist(),
                half=np.round((high-low)*.53, 3).tolist())


def audit(model, source):
    """Compare decoded geometry to CUDA at random points. No external Python source."""
    env = {}
    exec(compile(source, "<trusted exporter>", "exec"), env)
    n = np.asarray(env["N"])
    p = np.random.default_rng(7654).uniform(-.999,.999,(1024,3))
    x = (p+1)*.5*n
    actual = env["values"](x)[0].reshape(-1)
    with torch.no_grad():
        pred = model.predict(vec(p),model.expand(vec(1.),0),True).cpu().numpy().reshape(-1)-.48
    if not np.isfinite(actual).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite export")
    error = np.abs(actual-pred)
    print("ROUNDTRIP",float(error.max()),float(error.mean()),flush=True)
    if error.mean()>.003:
        raise ValueError("Quantized export differs from GPU predictor")
    return dict(max_error=float(error.max()),mean_error=float(error.mean()))


def train(name, spec, target, data, config):
    cap, seed = spec["cap_B"], spec.get("seed",711)
    family = spec["algorithm"]
    if family not in ("fourier","wave","siren","reflect"):
        from plan import registry
        entry=registry().get(family)
        if not entry or not re.fullmatch("idea_[a-z][a-z0-9_]{0,25}",family):
            raise ValueError("Choose a reviewed plugin")
        code=Path(__file__).with_name(family+".py").read_bytes()
        if digest(code)!=entry["sha256"] or cap<entry["minimum"] or not 0<=spec["variant"]<entry["variants"]:
            raise ValueError("Plugin or budget differs from registration")
    torch.manual_seed(seed)
    np.random.seed(seed)
    started = time.monotonic()
    m = importlib.import_module(family).build(cap, spec["variant"],config)
    m.center = vec(config["center"])
    m.scale = 1/vec(config["half"])
    if hasattr(m,'initialize'):
        m.initialize(target)
    rate = getattr(m,"rate_weight",0.)
    lr = m.lr*spec.get("lr_scale",1.)
    steps = spec.get("steps",[2400,6000,1400])
    batch = getattr(m, "batch",384)
    print("FITTING",name,spec,sum(t.numel() for t in m.vars),batch,config,flush=True)
    solve(m,lambda a,b:target.step(m,a,b),steps[0],lr,rate,"init",800)
    torch.manual_seed(seed+2)
    for mode, count, scale, samples in (("fit",steps[1],.42,144),("refine",steps[2],.105,208)):
        solve(m,raystep(m,data,batch,samples,spec.get("mask_weight",.11)),count,lr*scale,rate,mode,1000)
    with torch.no_grad():
        code=m.export()
    buf=code.encode("utf8")
    if not 0 < len(buf) <= cap:
        raise ValueError(f"{name} export {len(buf)} > {cap}")
    checks=audit(m,code)
    path=Path('models')/name
    path.mkdir(parents=True,exist_ok=True)
    (path/'world.py').write_bytes(buf)
    result=dict(spec=spec,bytes=len(buf),sha256=digest(buf),parameters=sum(t.numel() for t in m.vars),
                elapsed_s=round(time.monotonic()-started,3),batch=batch,steps=steps,**checks)
    save(path/'fit.json',result)
    print("EXPORTED",name,result,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan")
    p.add_argument("names",nargs="*")
    a=p.parse_args()
    os.chdir(ROOT)
    from score import training_only
    caps=training_only()
    records=load(a.plan)
    config=box()
    target=data=None
    for name in a.names or records.keys():
        if not re.fullmatch('[a-zA-Z0-9_-]+',name):
            raise ValueError("Invalid model name")
        spec=records[name]
        path=Path("models")/name
        if spec["cap_B"] not in caps:
            raise ValueError("Unregistered budget")
        if (path/'fit.json').is_file():
            meta=load(path/'fit.json')
            if meta['spec']!=spec or meta['sha256']!=digest((path/'world.py').read_bytes()):
                raise ValueError(f"Changed trial {name}, start in a new directory")
            print("RESUME",name,flush=True)
            continue
        if target is None:
            target=Targets()
            data=observations()
        train(name,spec,target,data,config)
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
