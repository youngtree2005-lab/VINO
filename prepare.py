"""Fetch and prepare SceneFun3D Task 1 splits from the workspace root."""
import argparse
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import numpy as np

RAW = Path("raw")
OUT = Path("processed")
META = Path("scenefun3d/benchmark_file_lists")
ASSETS = ("annotations.json", "crop_mask.npy", "laser_scan.ply")
SRC = Path("Volt/pointcept/datasets/preprocessing/scenefun3d/preprocess_scenefun3d.py")


def split_ids(pilot=False):
    ids = [(META / f"{part}_scenes.txt").read_text().split() for part in ("train", "val")]
    train, val = ids
    if len(set(train)) != 200 or len(set(val)) != 30 or set(train) & set(val):
        raise ValueError("Inconsistent official SceneFun3D splits")
    return (train[:4], val[:1]) if pilot else (train, val)


def load_volt():
    spec = importlib.util.spec_from_file_location("volt_prep", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def raw(scene, asset):
    return RAW / scene / f"{scene}_{asset}"


def get_file(scene, asset, attempts=12):
    path = raw(scene, asset)
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    url = f"https://cvg-data.inf.ethz.ch/scenefun3d/v1/train/{scene}/{path.name}"
    for attempt in range(attempts):
        if path.exists():
            return
        cmd = ["curl", "-fsSL", "--connect-timeout", "25", "--speed-limit", "100",
               "--speed-time", "150", "-C", "-", "-o", str(tmp), url]
        result = subprocess.run(cmd)
        if result.returncode == 0 and tmp.stat().st_size and not path.exists():
            tmp.replace(path)
            print("downloaded", path, path.stat().st_size, flush=True)
            return
        if path.exists():
            return
        if result.returncode in (33, 36) and tmp.exists():
            tmp.rename(tmp.with_name(tmp.name + ".incomplete"))
        time.sleep(min(300, 15 * 2**attempt))
    raise RuntimeError(f"Failed to download {scene}/{asset}, rerun to resume")


def process(scene, part, source):
    target = OUT / part / scene
    ready = target / "ready.json"
    if ready.is_file():
        return
    _, actual, count = source.process_scene(raw(scene, ASSETS[-1]), OUT, *split_ids(), set())
    assert actual == part
    crop = np.load(target / "crop_mask.npy")
    if crop.dtype != np.bool_ or crop.ndim != 1 or int(crop.sum()) != count:
        raise ValueError(f"invalid crop {scene}")
    annotations = json.loads(raw(scene, ASSETS[0]).read_text())["annotations"]
    gt = np.zeros(len(crop), np.uint16)
    excluded = np.zeros(len(crop), bool)
    instance = 0
    for item in annotations:
        indices = np.asarray(item["indices"], np.int64)
        if len(indices) and (indices.min() < 0 or indices.max() >= len(crop)):
            raise ValueError(f"invalid indices in {scene}")
        if item["label"] == "exclude":
            excluded[indices] = True
        else:
            instance += 1
            gt[indices] = 1000 * (1 + source.CLASSES[item["label"]]) + instance
    # Train on cropped points. Keep official evaluation GT in uncropped PLY order.
    y = np.load(target / "segment.npy")
    np.testing.assert_array_equal(y, gt[crop] // 1000)
    y[excluded[crop]] = -1
    np.save(target / "segment.npy", y)
    if part == "val":
        gt[excluded] = 255
        np.save(target / "gt.npy", gt)
        with (target / "gt.txt").open("wb") as fh:
            for chunk in np.array_split(gt, 32):
                fh.write(("\n".join(map(str, chunk.tolist())) + "\n").encode("ascii"))
    np.save(target / "positive.npy", np.flatnonzero(y > 0))
    info = dict(scene=scene, split=part, raw=len(crop), cropped=count,
                ignore=int((y == -1).sum()), counts=np.bincount(y[y >= 0], minlength=10).tolist())
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    tmp.replace(ready)
    print("prepared", info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--local", action="store_true", help="Process only complete downloads")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    args = parser.parse_args()
    source = load_volt()
    pairs = [(s, split) for split, scenes in zip(("train", "val"), split_ids(args.pilot))
             for s in scenes if not (args.skip_pilot and s in sum(split_ids(True), []))]

    def work(pair):
        s, part = pair
        for asset in ASSETS:
            if args.local:
                if not raw(s, asset).exists():
                    return
            else:
                get_file(s, asset)
        process(s, part, source)

    failed = []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(work, p): p for p in pairs}
        for job in concurrent.futures.as_completed(jobs):
            if job.exception():
                failed.append(jobs[job])
                print("FAILED", jobs[job], repr(job.exception()), flush=True)
    if failed:
        raise SystemExit(f"Unfinished scenes {failed}")


if __name__ == "__main__":
    main()
