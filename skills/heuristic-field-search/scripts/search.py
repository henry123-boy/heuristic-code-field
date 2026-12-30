#!/usr/bin/env python3
"""Build and publish a rate-distortion ladder from calibrated synthetic images.

Run on the compute host. The optional agent command receives text, never image
files or evaluator outputs. A reviewed execution plugin is required for a new
algorithm. Untrusted text does not become Python.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from stage import stage

HERE = Path(__file__).resolve().parent
PHASES = ["init","prepare","pilots","freeze","val","test"]
DEFAULT = [1000,5000,10000,20000,30000]


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="new directory or a compatible interrupted study")
    p.add_argument("--data", type=Path, required=True, help="scene folder or folder of split ZIPs")
    p.add_argument("--scene", required=True)
    p.add_argument("--caps", type=int, nargs="+", default=DEFAULT)
    p.add_argument("--counts", type=int, nargs=3, default=[100,100,200])
    p.add_argument("--history", choices=["fresh","replay"], required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--hours", type=float, default=6.,help="wall clock ceiling since the first invocation")
    p.add_argument("--until",choices=PHASES,default="test")
    p.add_argument("--agent-command", help="agy or trusted stdin CLI on the controller")
    p.add_argument("--allow-internal-fallback",action="store_true",
                   help="Continue with the internal policy after a failed agent call")
    p.add_argument("--agent-timeout",type=int,default=900,help="maximum seconds per agent invocation")
    p.add_argument("--review-file",type=Path,help="separate controller's bounded training review")
    a=p.parse_args()
    if a.agent_timeout < 1 or (a.allow_internal_fallback and not a.agent_command):
        p.error("Use a positive agent timeout. Fallback requires --agent-command")
    start=time.time()
    work=a.work.resolve()
    source=a.data.resolve()
    if a.work.is_symlink() or source.is_relative_to(work) or work.is_relative_to(source):
        p.error("Choose disjoint study and source directories")
    if min(a.caps)<1000 or a.workers<1 or min(a.counts)<1 or not math.isfinite(a.hours) or a.hours<=0:
        p.error("Caps must be >=1000. Use positive counts, workers and wall time")
    if a.agent_command and a.review_file:
        p.error("Use an agent command or an external review, not both")
    deadline=start+a.hours*3600
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="1")
    # Also support a pip CUDA runtime on hosts without a system toolkit.
    torch = importlib.util.find_spec("torch")
    if torch and torch.origin:
        nvidia = Path(torch.origin).resolve().parents[1] / "nvidia"
        if (nvidia / "cuda_runtime/include").is_dir():
            env.setdefault("CUDA_PATH", str(nvidia / "cuda_runtime"))
            libs = [str(x) for x in sorted(nvidia.glob("*/lib")) if x.is_dir()]
            if env.get("LD_LIBRARY_PATH"):
                libs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    def call(*args,cwd=work):
        timeout=deadline-time.time()
        if timeout<=0:
            raise TimeoutError("Budget exhausted. Existing outputs are retained.")
        print("RUN",*args,flush=True)
        child=subprocess.Popen([sys.executable,"-Bu",*map(str,args)],cwd=cwd,env=env,start_new_session=True)
        try:
            rc=child.wait(timeout=timeout)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
            raise
        if rc!=0:raise RuntimeError(f"{args[0]} failed, exit {rc}")
    def train(plan):
        # One CUDA process per new trial. Preserve completed files and verify
        # the recipe on recovery, then retry a crashed worker once.
        for name,spec in read(work/plan).items():
            folder=work/"models"/name
            if (folder/"fit.json").exists():
                done=read(folder/"fit.json")
                if done["spec"]!=spec or file_hash(folder/"world.py")!=done["sha256"]:
                    raise ValueError(f"Changed model or recipe for {name}")
                continue
            for attempt in range(2):
                try:
                    call("search/trainer.py",plan,name)
                    break
                except RuntimeError as exc:
                    event("retry" if not attempt else "failure",model=name,detail=str(exc))
                    if attempt: raise
    def event(name, **extra):
        item=dict(phase=name,time_unix=time.time(),**extra)
        print("PROGRESS",json.dumps(item),flush=True)
        with (work/"progress.jsonl").open("a") as f:
            print(json.dumps(item),file=f)
    common=("--caps",*a.caps,"--counts",*a.counts)
    if not work.exists():
        call(HERE/"harness.py",work,"--scene",a.scene,"--history",a.history,*common,cwd=HERE)
    cfg=read(work/"experiment.json")
    if (cfg["scene"],cfg["history"],cfg["caps"],cfg["counts"])!=(a.scene,a.history,a.caps,
            dict(zip(("train","val","test"),a.counts))):
        p.error("Study has different settings. Choose an empty path.")
    clock=work/"started.json"
    if not clock.exists():record(clock,dict(start=start))
    deadline=read(clock)["start"]+a.hours*3600
    locked=(work/"plan.lock.json").exists()
    decided=(work/"decision.json").exists()
    agents=work/"agents"
    if not locked and (work/"entrants.json").exists():
        call("finalize.py","freeze")
        locked=True
        event("recovered-freeze",plan=file_hash(work/"plan.lock.json"))
    failure=work/"agent-fallback.json"
    def fallback(task,exc):
        if not a.allow_internal_fallback or (work/"decision.json").exists():
            raise exc
        info=dict(task=task,error=str(exc))
        record(failure,info)
        event("agent-fallback",**info)
    def ask(task,*extra):
        try:
            call(HERE/"agents.py",task,"--root",agents,"--command",a.agent_command,
                 "--timeout",a.agent_timeout,*common,*extra)
        except RuntimeError as exc:
            fallback(task,exc)
    if a.agent_command and not locked and not decided:
        for task in ("propose","judge"):
            if not failure.exists():
                ask(task, *(["--diversify"] if task=="judge" else []))
    if not locked:
        training=stage(work,source,"train")
        event("train",**training)
        provenance=work/"train-source.json"
        if provenance.exists() and read(provenance)!=training:
            raise ValueError("Training set changed")
        record(provenance,training)
        if a.until=="init":return
        obs=work/"fit/observations.json"
        if not obs.is_file():call("search/prepare.py")
        if read(obs)["sha256"]!=file_hash(work/"fit/surface.npz"):
            raise ValueError("Training observations changed")
        if a.until=="prepare":return
        for phase,out in (("controls","train-base.json"),("pilots","train-pilot.json"),("extensions","train-extensions.json")):
            call("search/plan.py",phase)
            train(phase+".json")
            call("search/score.py","--workers",a.workers,"--plan",phase+".json","--output",out)
            event(phase,results=file_hash(work/out))
        call("search/policy.py","--collect")
        if a.until=="pilots":return
        review=a.review_file.resolve() if a.review_file else None
        if not decided:
            if a.agent_command and not failure.exists():
                ask("review","--input",work/"diagnostics.json")
                if not failure.exists():
                    review=agents/"review1.reply"
            if review:
                copy=work/"critic.txt"
                if review!=copy:shutil.copyfile(review,copy)
                try:
                    call("search/policy.py","--review","critic.txt")
                except RuntimeError as exc:
                    fallback("compile-review",exc)
                    call("search/policy.py")
            else:
                call("search/policy.py")
        else:
            old=read(work/"decision.json")
            if review and (not (work/"critic.txt").exists() or file_hash(review)!=file_hash(work/"critic.txt")):
                p.error("Cannot change a committed training decision")
            call("search/policy.py",*(["--review","critic.txt"] if old["policy"]=="external" else []))
        train("refits.json")
        call("search/score.py","--workers",a.workers,"--select")
        event("select",selected=read(work/"champions.json"))
        call("finalize.py","freeze")
        event("freeze",plan=file_hash(work/"plan.lock.json"))
    call("run.py","verify")
    if PHASES.index(a.until)<=PHASES.index("freeze"):return
    if not (work/"test-lock.json").exists():
        event("val",**stage(work,source,"val"))
    call("finalize.py","val","--workers",a.workers)
    if a.until=="val":return
    event("test",**stage(work,source,"test"))
    call("finalize.py","test","--workers",a.workers)
    call("bundle/verify.py")
    event("finished",bundle=str(work/"bundle"))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
