"""Run E-H on idle physical GPUs 4 and 5. Supervise from the project root."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from ablations import NEW_GROUPS, recipe, steps_for
from prepare import split_ids

CODE = Path(__file__).resolve().parent
LOG = Path("logs/efgh")
RUN = Path("runs/full")
DEVICES = (4,5)
METRICS = ("AP","AP50","AP25")


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False)+"\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def event(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def devices():
    out = subprocess.check_output(["nvidia-smi","-i","4,5",
          "--query-gpu=index,memory.used,memory.free,utilization.gpu",
          "--format=csv,noheader,nounits"],text=True,timeout=20)
    result = {}
    for line in out.splitlines():
        gpu, used, free, util = map(int,line.split(","))
        if gpu not in DEVICES:
            raise RuntimeError("Unexpected GPU")
        result[gpu] = dict(used_mib=used,free_mib=free,util=util)
    if set(result) != set(DEVICES):
        raise RuntimeError("Missing GPU")
    return result


def ready(gpu, sample):
    if gpu not in DEVICES:
        return False
    if sample["used_mib"] >= 500 or sample["util"] > 10:
        # The host reserves 20 GiB per device when its occupancy service is
        # running. Use only the remaining capacity, never stop that service.
        if sample["free_mib"] < 10240:
            return False
        procs = subprocess.run(["nvidia-smi","-i",str(gpu),
                "--query-compute-apps=process_name","--format=csv,noheader"],
                capture_output=True,text=True,timeout=15)
        if procs.returncode or procs.stdout.strip().splitlines()!=["/usr/local/libexec/gpu-occupier"]:
            return False
    with Path(f"gpu-{gpu}.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def launch(group, gpu, phase):
    if group not in tuple(NEW_GROUPS) or gpu not in DEVICES:
        raise ValueError((group,gpu))
    entry = {"smoke":"models.py","train":"train.py","reload":"validate.py"}[phase]
    cmd = ["bash",str(CODE/"gpu.sh"),str(gpu),str(CODE/entry),group]
    logfile = LOG / f"{group}-{phase}.log"
    with logfile.open("a") as out:
        print(time.strftime("%F %T"), " ".join(cmd), file=out,flush=True)
        proc = subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
    event("start",group,phase,gpu,proc.pid)
    return dict(gpu=gpu,proc=proc,phase=phase,log=logfile)


def check_train(g):
    folder = RUN/g
    cfg, done, met = [load(folder/(name+".json")) for name in ("config","finished","metrics")]
    ref = load(RUN/"D/config.json")
    if any(cfg[k]!=v for k,v in ref.items() if k not in ("group","steps","gpu")):
        raise ValueError("Initialization or baseline mismatch")
    total = steps_for(g)
    if not (cfg["group"]==met["group"]==g and cfg["gpu"] in DEVICES
            and cfg["steps"]==done["completed_steps"]==total and cfg["ablation"]==recipe(g,total)):
        raise ValueError("Run configuration mismatch")
    scored = [load(folder/f"metrics-{s}.json") for s in range(4000,total+1,4000)]
    for i, m in enumerate(scored,1):
        if (m["step"]!=i*4000 or m["group"]!=g or set(m["prediction_count"])!=set(ref["val"])
                or len(m["ground_truth"])!=561 or not all(math.isfinite(m[k]) for k in METRICS)):
            raise ValueError("Incomplete validation")
    if not (max(scored,key=lambda m:m["AP"])==met and done["best_step"]==met["step"] and done["AP"]==met["AP"]):
        raise ValueError("Wrong best checkpoint")
    history = [json.loads(line) for line in (folder/"training.jsonl").read_text().splitlines()]
    if [r["step"] for r in history]!=[1]+list(range(100,total+1,100)):
        raise ValueError("Incomplete history")
    if not all(math.isfinite(r["mean_loss"]) and math.isfinite(r["last_grad_norm"]) for r in history):
        raise ValueError("Divergent run")
    digest = sha(folder/"best.pth")
    (folder/"sha256.txt").write_text(f"{digest}  {g}/best.pth\n")
    return met


def verify(g, gpu):
    folder = RUN/g
    record, again = [load(folder/file) for file in ("metrics.json","recheck.json")]
    digest = sha(folder/"best.pth")
    delta = {k:abs(record[k]-again[k]) for k in METRICS}
    if (digest!=(folder/"sha256.txt").read_text().split()[0] or max(delta.values())>.001
            or set(record["prediction_count"])!=set(again["prediction_count"])
            or len(again["ground_truth"])!=561):
        raise ValueError("Checkpoint reload mismatch")
    save(folder/"verification.json",dict(group=g,gpu=gpu,validated=len(again["prediction_count"]),
        abs_delta=delta,sha256=digest,step=record["step"],full_match=all(again[k]==record[k] for k in again)))
    event("verified",g,gpu,record["step"],delta)


def status(g, job, problem):
    folder = RUN/g
    phase = "complete" if (folder/"verification.json").exists() else "waiting"
    data = dict(phase=phase,step=0,total=steps_for(g),validated=0)
    if job:
        data.update(phase=job["phase"],gpu=job["gpu"],pid=job["proc"].pid)
        data["quiet_s"] = round(time.time()-job["log"].stat().st_mtime)
        if data["quiet_s"]>480:
            data["alert"]="no new log for 8 minutes"
    if problem:
        data.update(phase="error",alert=problem)
    log = folder/"training.jsonl"
    if log.exists():
        lines = log.read_bytes().splitlines()
        if lines:
            try:
                row = json.loads(lines[-1])
                data.update(step=row["step"],mean_loss=round(row["mean_loss"],5),
                            seconds=row["seconds"],peak_mib=row["peak_mib"])
            except json.JSONDecodeError:
                pass
    files = list(folder.glob("metrics-*.json"))
    if files:
        latest = load(max(files,key=lambda p:int(p.stem.split("-")[-1])))
        data.update(validated=latest["step"],latest=[latest[k] for k in METRICS])
    if (folder/"metrics.json").exists():
        best = load(folder/"metrics.json")
        data.update(best_step=best["step"],best=[best[k] for k in METRICS])
    return data


def preflight():
    train,val = split_ids()
    if (len(train),len(val))!=(200,30) or set(train)&set(val):
        raise ValueError("Unexpected split")
    for part,scenes in [("train",train),("val",val)]:
        for scene in scenes:
            f = Path("processed")/part/scene
            for filename in ["ready.json","coord.npy","normal.npy","color.npy","segment.npy",
                             "positive.npy" if part=="train" else "crop_mask.npy"]:
                if not (f/filename).is_file():
                    raise FileNotFoundError(f/filename)
    d = load(RUN/"D/config.json")
    if d["train"]!=train or d["val"]!=val or sha(Path("weights/stage2.pth"))!=d["initialization"]["sha256"]:
        raise ValueError("Different dataset or checkpoint")
    for name in ("gpu.sh","prepare.py","points.py","evaluate.py","export_instances.py"):
        if sha(CODE/name)!=sha(Path("exp")/name):
            raise ValueError("Shared pipeline changed: "+name)
    save(LOG/"code.json",{name:sha(CODE/name) for name in ("ablation_queue.py","train.py","validate.py",
         "models.py","ablations.py","points.py","prepare.py","evaluate.py","export_instances.py","gpu.sh")})
    event("checked scenes",len(train),len(val),"and Stage 2")


def main():
    LOG.mkdir(exist_ok=True,parents=True)
    lock = (LOG/"supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    preflight()
    jobs, failures, stages = {}, {}, {}
    for g in NEW_GROUPS:
        if (RUN/g/"finished.json").is_file():
            check_train(g)
            if not (RUN/g/"verification.json").is_file():
                stages[g] = "reload"
        else:
            stages[g] = "smoke"
    idle = {gpu:0 for gpu in DEVICES}
    while True:
        for g,job in list(jobs.items()):
            code = job["proc"].poll()
            if code is None:
                continue
            del jobs[g]
            try:
                if code:
                    raise RuntimeError(f"{job['phase']} exit {code}. Inspect {job['log']}")
                if job["phase"]=="smoke":
                    stages[g] = "train"
                elif job["phase"]=="train":
                    event("trained",g,check_train(g)["AP"])
                    stages[g] = "reload"
                else:
                    verify(g,job["gpu"])
                    del stages[g]
            except Exception as exc:
                failures[g] = str(exc)
                event("failure",g,repr(exc))
        try:
            cards = devices()
        except (subprocess.SubprocessError,RuntimeError,ValueError) as exc:
            event("device query error",str(exc))
            time.sleep(15)
            continue
        for gpu in DEVICES:
            occupied = any(j["gpu"]==gpu for j in jobs.values())
            idle[gpu] = idle[gpu]+1 if not occupied and ready(gpu,cards[gpu]) else 0
            if idle[gpu]<2:
                continue
            picks = [g for g in stages if g not in failures and g not in jobs]
            if picks:
                g = min(picks,key=lambda x:("reload","train","smoke").index(stages[x]))
                event("available",gpu,cards[gpu])
                jobs[g] = launch(g,gpu,stages[g])
                idle[gpu] = 0
        groups = {g:status(g,jobs.get(g),failures.get(g)) for g in NEW_GROUPS}
        save(LOG/"status.json",dict(time=time.strftime("%F %T"),cards=cards,groups=groups,complete=not stages))
        if not stages:
            event("all verified")
            return
        if len(failures)==len(stages):
            raise RuntimeError(failures)
        time.sleep(12)


if __name__=="__main__":
    main()
