"""Resume the full run on GPUs 4 and 5 after data and pilot validation."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare import ASSETS, OUT, get_file, load_volt, process, raw, split_ids

LOG = Path("logs")
LOG.mkdir(exist_ok=True)


def file_ready(pair):
    scene, part = pair
    return (OUT / part / scene / "ready.json").is_file()


def dataset():
    volt = load_volt()
    all_pairs = [(s, p) for p, scenes in zip(("train", "val"), split_ids()) for s in scenes]
    while True:
        needed = [pair for pair in all_pairs if not file_ready(pair)]
        print(time.strftime("%F %T"), "prepared", len(all_pairs) - len(needed), "/", len(all_pairs), flush=True)
        if not needed:
            return
        complete = [p for p in needed if all(raw(p[0], a).is_file() for a in ASSETS)]
        if complete:
            for scene, part in complete:
                process(scene, part, volt)
            continue
        # When a local SFTP relay is making progress, accept its atomic uploads.
        marker = LOG / "relay.progress"
        if marker.exists() and time.time() - marker.stat().st_mtime < 480:
            time.sleep(45)
            continue

        def fetch(pair):
            for asset in ASSETS:
                get_file(pair[0], asset, attempts=2)

        with cf.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(fetch, pair) for pair in needed[:3]]
            for job in cf.as_completed(jobs):
                if job.exception():
                    print("download retry", repr(job.exception()), flush=True)
        time.sleep(5)


def queue(gpu, order):
    for group in order:
        output = Path("runs/full") / group
        command = ["bash", "exp/gpu.sh", str(gpu), "exp/train.py", group]
        if not (output / "finished.json").exists():
            print(time.strftime("%F %T"), " ".join(command), flush=True)
            with (LOG / f"full-{group}.log").open("a") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        done = json.loads((output / "finished.json").read_text())
        assert done["completed_steps"] == 20000
        assert (output / "metrics.json").is_file()
        with (output / "best.pth").open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        (output / "sha256.txt").write_text(f"{sha}  {group}/best.pth\n")
        print(time.strftime("%F %T"), "completed", group, flush=True)


def main():
    for group in "ABCD":
        folder = Path("runs/pilot") / group
        if not (folder / "finished.json").exists():
            raise RuntimeError(f"Finish and check pilot {group} first")
        if not (folder / "metrics.json").exists():
            raise RuntimeError(f"Check validation of {group} first")
    dataset()
    if "--data-only" in sys.argv:
        return
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(queue, 4, "DB"), pool.submit(queue, 5, "CA")]
        for job in cf.as_completed(workers):
            job.result()
    print("Full run finished.", flush=True)


if __name__ == "__main__":
    main()
